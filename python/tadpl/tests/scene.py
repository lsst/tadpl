# This file is part of tadpl.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# Use of this source code is governed by a 3-clause BSD-style
# license that can be found in the LICENSE file.

from __future__ import annotations

__all__ = ("Defect", "PointSource", "Scene", "SceneFields", "Source")

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import astropy.units as u
import numpy as np
import pydantic
from astropy.coordinates import SkyCoord

from .._geom import XY, Box, NoOverlapError
from .._image import Image
from .._mask import Mask, MaskPlane, MaskSchema
from .._masked_image import MaskedImage
from .._transforms import SkyProjection
from ..fields import BaseField, ChebyshevField, compute_unit_conversion_scaling
from ..psfs import GaussianPointSpreadFunction, PointSpreadFunction
from ..serialization import Quantity, Unit


class Source(ABC):
    """A synthetic source that can be inserted into a test scene.

    Sources are additive and generate Poisson noise.
    """

    @property
    def mask_planes(self) -> tuple[MaskPlane, ...]:
        """Mask planes set by this source."""
        return ()

    @abstractmethod
    def bbox(self, sky_projection: SkyProjection, psf: PointSpreadFunction) -> Box:
        """Return the bounding box of the pixels affected by this source.

        Parameters
        ----------
        sky_projection
            Mapping from sky coordinates to pixel coordinates.
        psf
            Point-spread function of the image.
        """
        raise NotImplementedError()

    @abstractmethod
    def render(self, sky_projection: SkyProjection, psf: PointSpreadFunction, mask: Mask) -> Image:
        """Render the source into an image.

        Parameters
        ----------
        sky_projection
            Mapping from sky coordinates to pixel coordinates.
        psf
            Point-spread function of the image.
        mask
            Subimage of the scene's mask covering this source's bounding box
            (clipped to the scene), to modify in place.

        Notes
        -----
        The returned `..Image` may cover the source's full `bbox` or just the
        clipped area covered by ``mask.bbox``.
        """
        raise NotImplementedError()


class PointSource(pydantic.BaseModel, Source):
    """A synthetic point source with its location in sky coordinates."""

    ra: Quantity = pydantic.Field(description="Right ascension (ICRS).")
    dec: Quantity = pydantic.Field(description="Declination (ICRS).")
    flux: Quantity = pydantic.Field(description="Total flux; may have instrumental or calibrated units.")

    @property
    def sky_position(self) -> SkyCoord:
        """The position of the source in sky coordinates."""
        return SkyCoord(self.ra, self.dec, frame="icrs")

    def pixel_position(self, sky_projection: SkyProjection) -> XY[float]:
        """Return the position of the source in pixel coordinates.

        Parameters
        ----------
        sky_projection
            Mapping from sky coordinates to pixel coordinates.
        """
        return sky_projection.sky_to_pixel(self.sky_position)

    def bbox(self, sky_projection: SkyProjection, psf: PointSpreadFunction) -> Box:
        return psf.compute_stellar_bbox(**self.pixel_position(sky_projection)._asdict())

    def render(self, sky_projection: SkyProjection, psf: PointSpreadFunction, mask: Mask) -> Image:
        psf_image = psf.compute_stellar_image(**self.pixel_position(sky_projection)._asdict())
        return Image(
            psf_image.array * self.flux.value,
            bbox=psf_image.bbox,
            unit=self.flux.unit,
            sky_projection=sky_projection,
        )


class Defect(pydantic.BaseModel):
    """A synthetic defect that can be added to a test scene.

    Defects set image and optionally variance values within a rectangle to
    a constant.
    """

    bbox: Box = pydantic.Field(description="Pixel region affected by the defect.")
    value: Quantity = pydantic.Field(description="Value to set the image plane to.")
    variance: Quantity | None = pydantic.Field(
        default=None, description="Value to set the variance plane to."
    )
    mask_planes: dict[str, str] = pydantic.Field(
        default_factory=dict,
        description=(
            "Mask planes set (via union update) by this defect, as a mapping from name to description."
        ),
    )


class SceneFields(pydantic.BaseModel):
    """A struct holding the attributes of a `Scene` that are trivially
    serializable to JSON.
    """

    bbox: Box = pydantic.Field(description="Bounding box of the output image.")
    unit: Unit = pydantic.Field(default=u.nJy, description="Units for image pixels.")
    bg_noise_variance: Quantity = pydantic.Field(
        # A missing value is replaced with zero in the scene units by
        # _default_bg_variance; this literal only keeps the field optional
        # in the JSON schema.
        default=0.0 * u.nJy**2,
        description="Background noise added to every pixel (variance); defaults to zero in the scene units.",
    )
    source_noise_gain: Quantity = pydantic.Field(
        default=0.0 * u.dimensionless_unscaled,
        description=(
            "Noise from sources (variance), as a multiplier on the flux.  "
            "May be dimensionless or relate instrumental to calibrated units or vice versa."
        ),
    )
    saturation_level: Quantity | None = pydantic.Field(
        default=None,
        description="Maximum flux; post-noise pixels values above this threshold are set to it.",
    )
    saturation_plane: MaskPlane = pydantic.Field(
        default=MaskPlane("SATURATED", "Pixel value was clipped by saturation."),
        description="Mask plane set when the saturation_level limit is hit.",
    )
    defects: list[Defect] = pydantic.Field(default_factory=list, description="Defects to add to the scene.")
    mask_planes: dict[str, str] = pydantic.Field(
        default_factory=dict,
        description=(
            "Planes for the attached mask, as a mapping from name to description.  Additional planes from "
            "defects or scene sources that are not listed here are appended by `mask_schema`. "
            "`saturation_plane` is also appended if saturation_level is not None."
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _default_bg_variance(cls, data: Any) -> Any:
        """Replace an unset background variance with zero in scene units."""
        if isinstance(data, dict) and data.get("bg_noise_variance") is None:
            data = {**data, "bg_noise_variance": 0.0 * u.Unit(data.get("unit", u.nJy)) ** 2}
        return data


class Scene:
    """A test helper for producing simple images.

    Parameters
    ----------
    fields
        The trivially-serializable fields that describe the scene.
    sky_projection
        The projection that maps the image to the sky.
    psf
        The point-spread function of the image.
    psf_fwhm
        The FWHM (in pixels) of a Gaussian PSF.  Ignored if ``psf`` is
        provided.
    psf_stamp_factor
        The Gaussian PSF stamp size as a multiple of ``psf_fwhm``.  Ignored if
        ``psf`` is provided.
    photometric_scaling
        An optional mapping that multiplies instrumental units (e.g.
        ``electron``) to yield calibrated units (e.g. ``nJy``).  Must be
        provided if other fields use mixed units.
    photometric_factor
        A scalar quantity that should be used to construct a constant
        ``photometric_scaling``.  Ignored if ``photometric_scaling`` is
        provided.
    sources
        Sources to add to the scene.  Note that additional sources can be
        passed to `render_sources` or `render_scene`, and that often works
        better for sources that are rendered onto multiple scenes.
    """

    def __init__(
        self,
        fields: SceneFields,
        sky_projection: SkyProjection,
        *,
        psf: PointSpreadFunction | None = None,
        psf_fwhm: float = 4.0,
        psf_stamp_factor: float = 6.0,
        photometric_scaling: BaseField | None = None,
        photometric_factor: u.Quantity | None = None,
        sources: Iterable[Source] = (),
    ):
        self._fields = fields
        self.sky_projection = sky_projection
        if psf is None:
            psf = GaussianPointSpreadFunction(
                sigma=psf_fwhm / 2.3548200450309493,
                bounds=self._fields.bbox,
                stamp_size=math.ceil(psf_stamp_factor * psf_fwhm) | 1,
            )
        self._psf = psf
        if photometric_scaling is None and photometric_factor is not None:
            photometric_scaling = ChebyshevField(
                bounds=self._fields.bbox,
                coefficients=np.array([[photometric_factor.value]]),
                unit=photometric_factor.unit,
            )
        if photometric_scaling is not None and photometric_scaling.unit is None:
            raise ValueError("photometric_scaling fields must have units.")
        self._photometric_scaling = photometric_scaling
        self.sources = list(sources)

    @property
    def bbox(self) -> Box:
        """Bounding box of the output image (`~tadpl.Box`)."""
        return self._fields.bbox

    @property
    def unit(self) -> u.UnitBase:
        """Units for image pixels (`astropy.units.UnitBase`)."""
        return self._fields.unit

    @property
    def bg_noise_variance(self) -> u.Quantity:
        """Background noise added to every pixel, as a variance
        (`astropy.units.Quantity`).
        """
        return self._fields.bg_noise_variance

    @bg_noise_variance.setter
    def bg_noise_variance(self, value: u.Quantity) -> None:
        self._fields.bg_noise_variance = value

    @property
    def source_noise_gain(self) -> u.Quantity:
        """Noise from sources (variance), as a multiplier on the flux
        (`astropy.units.Quantity`).
        """
        return self._fields.source_noise_gain

    @source_noise_gain.setter
    def source_noise_gain(self, value: u.Quantity) -> None:
        self._fields.source_noise_gain = value

    @property
    def saturation_level(self) -> u.Quantity | None:
        """Maximum flux; post-noise pixel values above this threshold are set
        to it (`astropy.units.Quantity` | `None`).
        """
        return self._fields.saturation_level

    @saturation_level.setter
    def saturation_level(self, value: u.Quantity | None) -> None:
        self._fields.saturation_level = value

    @property
    def saturation_plane(self) -> MaskPlane:
        """Mask plane set when the saturation_level limit is hit
        (`~tadpl.MaskPlane`).
        """
        return self._fields.saturation_plane

    @saturation_plane.setter
    def saturation_plane(self, value: MaskPlane) -> None:
        self._fields.saturation_plane = value

    @property
    def defects(self) -> list[Defect]:
        """Defects to add to the scene (`list` [`Defect`])."""
        return self._fields.defects

    @defects.setter
    def defects(self, value: list[Defect]) -> None:
        self._fields.defects = value

    @property
    def mask_planes(self) -> dict[str, str]:
        """Planes for the attached mask, as a mapping from name to description
        (`dict` [`str`, `str`]).
        """
        return self._fields.mask_planes

    @mask_planes.setter
    def mask_planes(self, value: dict[str, str]) -> None:
        self._fields.mask_planes = value

    @property
    def psf(self) -> PointSpreadFunction:
        """Point-spread function of the image
        (`~tadpl.psfs.PointSpreadFunction`).
        """
        return self._psf

    @property
    def photometric_scaling(self) -> BaseField | None:
        """Mapping from instrumental to calibrated units
        (`~tadpl.fields.BaseField` | `None`).
        """
        return self._photometric_scaling

    def mask_schema(self, dtype: np.typing.DTypeLike = np.uint8) -> MaskSchema:
        """Return the schema of the mask associated with this scene.

        Parameters
        ----------
        dtype
            The numpy data type of the mask arrays that use this schema.
        """
        planes = {k: MaskPlane(k, v) for k, v in self._fields.mask_planes.items()}
        for defect in self._fields.defects:
            for name, description in defect.mask_planes.items():
                planes.setdefault(name, MaskPlane(name, description))
        for source in self.sources:
            for plane in source.mask_planes:
                planes.setdefault(plane.name, plane)
        if self._fields.saturation_level is not None:
            planes.setdefault(self._fields.saturation_plane.name, self._fields.saturation_plane)
        return MaskSchema(planes.values(), dtype=dtype)

    def render_sources(
        self,
        *,
        sources: Iterable[Source] = (),
        image_dtype: np.typing.DTypeLike = np.float32,
        mask_dtype: np.typing.DTypeLike = np.uint8,
    ) -> tuple[Image, Mask]:
        """Render the image and mask, with no noise and no defects.

        Parameters
        ----------
        sources
            Sources to add to the scene, in addition to those in the `sources`
            field.  Any mask planes added by these sources must have already
            been included in the `mask_planes` field.
        image_dtype
            The numpy data type of the image plane.
        mask_dtype
            The numpy data type of the mask plane.

        Notes
        -----
        Sources are clipped to the scene's bounding box, and sources whose
        bounding boxes do not overlap it are not rendered.
        """
        image = Image(
            0,
            bbox=self._fields.bbox,
            dtype=image_dtype,
            unit=self._fields.unit,
            sky_projection=self.sky_projection,
        )
        mask = Mask(
            schema=self.mask_schema(mask_dtype),
            bbox=self._fields.bbox,
            sky_projection=self.sky_projection,
        )
        for source in (*self.sources, *sources):
            try:
                declared = source.bbox(self.sky_projection, self._psf)
                bbox = declared.intersection(self._fields.bbox)
            except NoOverlapError:
                continue
            rendered = source.render(self.sky_projection, self._psf, mask[bbox])
            if rendered.bbox != declared and rendered.bbox != bbox:
                raise RuntimeError(
                    f"Source {source} renders {rendered.bbox} instead of {declared} or {bbox}."
                )
            scaling = compute_unit_conversion_scaling(
                rendered.unit, self._fields.unit, self._photometric_scaling, bbox, image_dtype
            )
            if scaling is None:
                image[bbox].array += rendered[bbox].array
            else:
                image[bbox].array += rendered[bbox].array * scaling
        return image, mask

    def add_noise(
        self,
        image: Image,
        mask: Mask,
        *,
        rng: np.random.Generator | None = None,
        variance_dtype: np.typing.DTypeLike = np.float32,
    ) -> MaskedImage:
        """Add noise to a source-only image and return a `.MaskedImage`.

        Parameters
        ----------
        image
            Image to add noise to (in place); returned as a component.
        mask
            Mask to propagate into the MaskedImage as a component.
        rng
            Random number generator used to actually add noise.  If not
            provided, no noise will be added to the ``image`` plane but the
            variance plane will be set as if it had been.
        variance_dtype
            The numpy data type of the variance plane.

        Notes
        -----
        This adds Gaussian noise; it mimics the noise in real astronomical
        observations in the high-background limit where Poisson can be safely
        approximated as Gaussian.
        """
        unit = self._fields.unit
        variance = np.zeros(image.bbox.shape, dtype=np.float64)
        try:
            variance += self._fields.bg_noise_variance.to_value(unit**2)
        except u.UnitConversionError:
            scaling = compute_unit_conversion_scaling(
                self._fields.bg_noise_variance.unit**0.5,
                unit,
                self._photometric_scaling,
                image.bbox,
                variance_dtype,
            )
            variance += self._fields.bg_noise_variance.value * (
                1.0 if scaling is None else np.square(scaling)
            )
        gain = self._fields.source_noise_gain
        if gain.unit.is_unity():
            variance += gain.value * image.array
        else:
            scaling = compute_unit_conversion_scaling(
                gain.unit * unit, unit**2, self._photometric_scaling, image.bbox, variance_dtype
            )
            if scaling is None:
                variance += gain.value * image.array
            else:
                variance += gain.value * image.array * scaling
        if rng is not None:
            image.array += rng.normal(0.0, np.sqrt(variance))
        return MaskedImage(
            image,
            mask=mask,
            variance=Image(
                variance,
                bbox=image.bbox,
                dtype=variance_dtype,
                unit=unit**2,
                sky_projection=self.sky_projection,
            ),
        )

    def add_defects(self, masked_image: MaskedImage) -> None:
        """Add defects and saturation to a `.MaskedImage`.

        Parameters
        ----------
        masked_image
            Image to modify in place.

        Notes
        -----
        Saturation is applied before defects.
        """
        unit = self._fields.unit
        if (level := self._fields.saturation_level) is not None:
            scaling = compute_unit_conversion_scaling(
                level.unit,
                unit,
                self._photometric_scaling,
                masked_image.bbox,
                masked_image.image.array.dtype,
            )
            level_values = level.value * (1.0 if scaling is None else scaling)
            over = masked_image.image.array > level_values
            np.copyto(masked_image.image.array, level_values, where=over)
            masked_image.mask.set(self._fields.saturation_plane.name, over)
        for defect in self._fields.defects:
            scaling = compute_unit_conversion_scaling(
                defect.value.unit,
                unit,
                self._photometric_scaling,
                defect.bbox,
                masked_image.image.array.dtype,
            )
            masked_image.image[defect.bbox].array[...] = defect.value.value * (
                1.0 if scaling is None else scaling
            )
            if defect.variance is not None:
                variance = masked_image.variance[defect.bbox]
                try:
                    values = defect.variance.to_value(unit**2)
                except u.UnitConversionError:
                    variance_scaling = compute_unit_conversion_scaling(
                        defect.variance.unit**0.5,
                        unit,
                        self._photometric_scaling,
                        defect.bbox,
                        variance.array.dtype,
                    )
                    values = defect.variance.value * (
                        1.0 if variance_scaling is None else np.square(variance_scaling)
                    )
                variance.array[...] = values
            for name in defect.mask_planes:
                masked_image.mask[defect.bbox].set(name)

    def render_scene(
        self, sources: Iterable[Source] = (), *, rng: np.random.Generator | None = None
    ) -> MaskedImage:
        """Render the full scene, including sources, noise, and defects.

        Parameters
        ----------
        sources
            Sources to add to the scene, in addition to those in the `sources`
            field.  Any mask planes added by these sources must have already
            been included in the `mask_planes` field.
        rng
            Random number generator used to actually add noise.  If not
            provided, no noise will be added to the image plane but the
            variance plane will be set as if it had been.
        """
        image, mask = self.render_sources(sources=sources)
        masked_image = self.add_noise(image, mask, rng=rng)
        self.add_defects(masked_image)
        return masked_image
