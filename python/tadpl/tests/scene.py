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

import astropy.units as u
import numpy as np
import pydantic
from astropy.coordinates import SkyCoord

from .._geom import XY, Box
from .._image import Image
from .._mask import Mask, MaskPlane, MaskSchema
from .._masked_image import MaskedImage
from .._transforms import SkyProjection
from ..fields import BaseField, ChebyshevField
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
            Mask to modify in place.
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
        return Image(psf_image.array * self.flux.value, unit=self.flux.unit, sky_projection=sky_projection)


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
        default=0.0 * u.nJy**2, description="Background noise added to every pixel (variance)."
    )
    source_noise_gain: Quantity = pydantic.Field(  # TODO: is this actually analogous to the detector gain?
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
        default=MaskPlane("SATURATED", "Pixel was value was clipped by saturation."),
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
                stamp_size=math.ceil(psf_stamp_factor * psf_fwhm),
            )
        self.psf = psf
        if photometric_scaling is None and photometric_factor is not None:
            photometric_scaling = ChebyshevField(
                bounds=self._fields.bbox,
                coefficients=np.array([[photometric_factor.value]]),
                unit=photometric_factor.unit,
            )
        self.photometric_scaling = photometric_scaling
        self.sources = list(sources)

    # TODO: __getattr__ (etc) or forwarders for _fields entries.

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
        """
        raise NotImplementedError("TODO")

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
            Image do add noise to (in place); returned as a component.
        mask
            Mask to propagate into the MaskedImage as a component.
        rng
            Random number generatator used to actually add noise.  If not
            provided, no noise will be added to the ``image`` plane but the
            variance plane will be set as if it had been.
        variance_dtype
            The numpy data type of the variance plane.

        Notes
        -----
        This adds Gaussian noise; it mimicks the noise in real astronomical
        observations in the high-background limit where Poisson can be safely
        approximated as Gaussian.
        """
        raise NotImplementedError("TODO")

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
        raise NotImplementedError("TODO")

    def render_scene(
        self, sources: Iterable[Source] = (), *, rng: np.random.Generator | None = None
    ) -> MaskedImage:
        """Render the full scence, including sources, noise, and defects.

        Parameters
        ----------
        sources
            Sources to add to the scene, in addition to those in the `sources`
            field.  Any mask planes added by these sources must have already
            been included in the `mask_planes` field.
        rng
            Random number generatator used to actually add noise.  If not
            provided, no noise will be added to the image plane but the
            variance plane will be set as if it had been.
        """
        raise NotImplementedError("TODO")
