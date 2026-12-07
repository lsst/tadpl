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

__all__ = ("MaskedImage", "MaskedImageSerializationModel")

import functools
from collections.abc import Callable, Mapping, Sequence
from types import EllipsisType
from typing import Any, ClassVar

import astropy.io.fits
import astropy.units
import astropy.wcs
import numpy as np
import pydantic

from . import fits
from ._generalized_image import GeneralizedImage
from ._geom import Box
from ._image import DEFAULT_PIXEL_FRAME, Image, ImageSerializationModel
from ._mask import Mask, MaskSchema, MaskSerializationModel
from ._transforms import Frame, SkyProjection, SkyProjectionSerializationModel
from .describe import DescribeOptions, FieldRole, Report, ReportField
from .serialization import (
    ArchiveTree,
    ArrayReferenceModel,
    InlineArrayModel,
    InputArchive,
    InvalidParameterError,
    MetadataValue,
    OutputArchive,
)
from .utils import is_none


class MaskedImage(GeneralizedImage):
    """A multi-plane image with data (image), mask, and variance planes.

    Parameters
    ----------
    image
        The main image plane.  If this has a `SkyProjection`, it will be used
        for all planes unless a ``sky_projection`` is passed separately.
    mask
        A bitmask image that annotates the main image plane.  Must have the
        same bounding box as ``image`` if provided.  Any attached
        ``sky_projection`` is replaced (possibly by `None`).
    variance
        The per-pixel uncertainty of the main image as an image of variance
        values.  Must have the same bounding box as ``image`` if provided, and
        its units must be the square of ``image.unit`` or `None`.
        Values default to ``1.0``.  Any attached ``sky_projection`` is replaced
        (possibly by `None`).
    mask_schema
        Schema for the mask plane.  Must be provided if and only if ``mask`` is
        not provided.
    sky_projection
        Projection that maps the pixel grid to the sky.
    metadata
        Arbitrary flexible metadata to associate with the image.
    """

    def __init__(
        self,
        image: Image,
        *,
        mask: Mask | None = None,
        variance: Image | None = None,
        mask_schema: MaskSchema | None = None,
        sky_projection: SkyProjection[Any] | None = None,
        metadata: dict[str, MetadataValue] | None = None,
    ) -> None:
        super().__init__(metadata)
        if sky_projection is None:
            sky_projection = image.sky_projection
        else:
            image = image.view(sky_projection=sky_projection)
        if mask is None:
            if mask_schema is None:
                raise TypeError("'mask_schema' must be provided if 'mask' is not.")
            mask = Mask(schema=mask_schema, bbox=image.bbox, sky_projection=sky_projection)
        elif mask_schema is not None:
            raise TypeError("'mask_schema' may not be provided if 'mask' is.")
        else:
            if image.bbox != mask.bbox:
                raise ValueError(f"Image ({image.bbox}) and mask ({mask.bbox}) bboxes do not agree.")
            mask = mask.view(sky_projection=sky_projection)
        if variance is None:
            variance = Image(
                1.0,
                dtype=np.float32,
                bbox=image.bbox,
                unit=None if image.unit is None else image.unit**2,
                sky_projection=sky_projection,
            )
        else:
            if image.bbox != variance.bbox:
                raise ValueError(f"Image ({image.bbox}) and variance ({variance.bbox}) bboxes do not agree.")
            variance = variance.view(sky_projection=sky_projection)
            if image.unit is None:
                if variance.unit is not None:
                    raise ValueError(f"Image has no units but variance does ({variance.unit}).")
            elif variance.unit is None:
                variance = variance.view(unit=image.unit**2)
            elif variance.unit != image.unit**2:
                raise ValueError(
                    f"Variance unit ({variance.unit}) should be the square of the image unit ({image.unit})."
                )
        self._image = image
        self._mask = mask
        self._variance = variance

    @property
    def image(self) -> Image:
        """The main image plane (`~tadpl.Image`)."""
        return self._image

    @property
    def mask(self) -> Mask:
        """The mask plane (`~tadpl.Mask`).

        Assigning a new `~tadpl.Mask` (for example one returned by
        `~tadpl.Mask.add_planes`) replaces the mask plane.  The new mask
        must share this image's bounding box; its sky projection is replaced
        with the image's.
        """
        return self._mask

    @mask.setter
    def mask(self, value: Mask) -> None:
        if value.bbox != self._image.bbox:
            raise ValueError(f"Image ({self._image.bbox}) and mask ({value.bbox}) bboxes do not agree.")
        if self._image.sky_projection != value.sky_projection:
            raise ValueError("Image sky projection and new mask sky projection do not agree")
        # Use a view to ensure that the WCS instances across the masked image
        # are the same projections.
        self._mask = value.view(sky_projection=self._image.sky_projection)

    @property
    def variance(self) -> Image:
        """The variance plane (`~tadpl.Image`)."""
        return self._variance

    @property
    def bbox(self) -> Box:
        """The bounding box shared by all three image planes
        (`~tadpl.Box`).
        """
        return self._image.bbox

    @property
    def unit(self) -> astropy.units.UnitBase | None:
        """The units of the image plane (`astropy.units.Unit` | `None`)."""
        return self._image.unit

    @property
    def sky_projection(self) -> SkyProjection[Any] | None:
        """The projection that maps the pixel grid to the sky
        (`~tadpl.SkyProjection` | `None`).
        """
        return self._image.sky_projection

    def __getitem__(self, bbox: Box | EllipsisType) -> MaskedImage:
        bbox, _ = self._handle_getitem_args(bbox)
        return self._transfer_metadata(
            MaskedImage(
                # Projection and obs_info propagate from the image.
                self.image[bbox],
                mask=self.mask[bbox],
                variance=self.variance[bbox],
            ),
            bbox=bbox,
        )

    def __setitem__(self, bbox: Box | EllipsisType, value: MaskedImage) -> None:
        self._image[bbox] = value.image
        self._mask[bbox] = value.mask
        self._variance[bbox] = value.variance

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this masked image.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options; forwarded to all children.
        """
        # The image and mask schema are rendered as children below, and the
        # image renders as ``Image(bbox, dtype)``, which would restate the
        # shared bbox.  Both are REPR_ONLY so only repr sees them.
        fields = [
            ReportField(
                label="image",
                value=self.image,
                repr_value=repr(self.image),
                positional=True,
                role=FieldRole.REPR_ONLY,
            ),
            ReportField(
                label="mask_schema",
                value=self.mask.schema,
                repr_value=repr(self.mask.schema),
                role=FieldRole.REPR_ONLY,
            ),
            ReportField(label="bbox", value=self.bbox, repr_value=repr(self.bbox), role=FieldRole.DERIVED),
        ]
        summary = f"MaskedImage({self.image!s}, {list(self.mask.schema.names)})"
        if options.brief:
            return Report(type_name="MaskedImage", summary=summary, fields=fields)
        plane = options.for_child("sky_projection", "bbox")
        children = {
            "image": self._image._describe(plane),
            "mask": self._mask._describe(plane),
            "variance": self._variance._describe(plane),
        }
        if self.sky_projection is not None:
            children["sky_projection"] = self.sky_projection._describe(options.for_child(), bbox=self.bbox)
        return Report(
            type_name="MaskedImage",
            summary=summary,
            fields=fields,
            children=children,
        )

    def copy(self) -> MaskedImage:
        """Deep-copy the masked image and metadata."""
        return self._transfer_metadata(
            MaskedImage(image=self._image.copy(), mask=self._mask.copy(), variance=self._variance.copy()),
            copy=True,
        )

    def serialize(self, archive: OutputArchive[Any]) -> MaskedImageSerializationModel[Any]:
        """Serialize the masked image to an output archive.

        Parameters
        ----------
        archive
            Archive to write to.
        """
        return self._serialize_impl(MaskedImageSerializationModel, archive)

    def _serialize_impl[M: MaskedImageSerializationModel[Any]](
        self, model_type: type[M], archive: OutputArchive[Any]
    ) -> M:
        serialized_image = archive.serialize_direct(
            "image", functools.partial(self.image.serialize, save_projection=False)
        )
        serialized_mask = archive.serialize_direct(
            "mask", functools.partial(self.mask.serialize, save_projection=False)
        )
        serialized_variance = archive.serialize_direct(
            "variance", functools.partial(self.variance.serialize, save_projection=False)
        )
        serialized_projection = (
            archive.serialize_direct("sky_projection", self.sky_projection.serialize)
            if self.sky_projection is not None
            else None
        )
        # When M is a subclass of MaskedImageSerializationModel, it probably
        # has fields that aren't being set here. We're intentionally making use
        # of the fact that model_construct doesn't guard against that so we can
        # instead set them in a subclass implementation later, after calling
        # super() to construct an instance of the right type. MyPy is actually
        # fine with this, but only because it incorrectly thinks model_type is
        # only ever MaskedImageSerializationModel, not a subclass, and that
        # makes it incorrectly unhappy about the return type.
        return model_type.model_construct(  # type: ignore[return-value]
            image=serialized_image,
            mask=serialized_mask,
            variance=serialized_variance,
            sky_projection=serialized_projection,
            metadata=self._metadata,
        )

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[MaskedImageSerializationModel[P]]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return MaskedImageSerializationModel[pointer_type]  # type: ignore

    @classmethod
    def from_hdu_list(
        cls,
        hdu_list: astropy.io.fits.HDUList,
        *,
        fits_wcs_frame: Frame | None = DEFAULT_PIXEL_FRAME,
    ) -> MaskedImage:
        """Reconstruct a `~tadpl.MaskedImage` from a cut-down
        ``tadpl`` FITS HDU list.

        This assumes the ``PRIMARY``, ``IMAGE``, ``MASK``, and ``VARIANCE``
        HDUs written for the masked-image cut-outs produced by
        ``dax_images_cutout``: a real ``tadpl`` file with its JSON-tree,
        index, and any nested-archive HDUs dropped.  The reconstructed object
        can be re-serialized as a normal ``tadpl`` file (with schema and
        index) so it can be read with the full ``tadpl`` infrastructure.

        Parameters
        ----------
        hdu_list
            HDU list with ``IMAGE``, ``MASK``, and ``VARIANCE`` extensions and
            a primary HDU.
        fits_wcs_frame
            Pixel-grid `~tadpl.Frame` for the
            `~tadpl.SkyProjection` reconstructed from the FITS WCS.
            Defaults to a plain pixel frame; pass `None` to skip attaching a
            projection.

        Returns
        -------
        `~tadpl.MaskedImage`
            The reconstructed masked image.

        Raises
        ------
        ValueError
            Raised if the ``MASK`` HDU has no ``MSKN`` mask-plane cards, since
            the mask schema cannot then be reconstructed, or if ``hdu_list``
            contains more than one ``MASK`` HDU (multiple ``MASK``
            extensions, distinguished by ``EXTVER``, are not handled here and
            would otherwise be silently dropped).

        Notes
        -----
        The mask planes are read from the self-describing
        ``MSKN``/``MSKM``/``MSKD`` cards written by ``tadpl``.

        The headers of the HDUs in ``hdu_list`` are modified in place: the WCS
        and mask-schema cards interpreted here are stripped from the caller's
        headers.
        """
        n_mask_hdus = sum(1 for hdu in hdu_list if hdu.name == "MASK")
        if n_mask_hdus > 1:
            raise ValueError(
                f"Found {n_mask_hdus} MASK HDUs; from_hdu_list supports only a single MASK "
                "extension and would otherwise silently drop mask information from the others."
            )
        mask_hdu = hdu_list["MASK"]
        # Checked before any HDU is read, because reading strips headers.
        Mask._check_cutdown_header(mask_hdu.header)
        opaque_metadata = fits.FitsOpaqueMetadata()
        opaque_metadata.add_cutdown_primary_header(hdu_list[0].header)
        image = Image._read_cutdown_hdu(hdu_list["IMAGE"], opaque_metadata, fits_wcs_frame=fits_wcs_frame)
        mask = Mask._read_cutdown_hdu(mask_hdu, opaque_metadata)
        variance = Image._read_cutdown_hdu(hdu_list["VARIANCE"], opaque_metadata)
        result = cls(image, mask=mask, variance=variance)
        result._opaque_metadata = opaque_metadata
        return result


class MaskedImageSerializationModel[P: pydantic.BaseModel](ArchiveTree):
    """A Pydantic model used to represent a serialized `MaskedImage`."""

    SCHEMA_NAME: ClassVar[str] = "masked_image"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    PUBLIC_TYPE: ClassVar[type] = MaskedImage

    image: ImageSerializationModel[P] = pydantic.Field(description="The main data image.")
    mask: MaskSerializationModel[P] = pydantic.Field(
        description="Bitmask that annotates the main image's pixels."
    )
    variance: ImageSerializationModel[P] = pydantic.Field(
        description="Per-pixel variance estimates for the main image."
    )
    sky_projection: SkyProjectionSerializationModel[P] | None = pydantic.Field(
        default=None,
        exclude_if=is_none,
        description="Projection that maps the pixel grid to the sky.",
    )

    @property
    def bbox(self) -> Box:
        """The bounding box of the image."""
        return self.image.bbox

    @property
    def unit(self) -> astropy.units.UnitBase | None:
        """The units of the image plane, if any."""
        return self.image.unit

    def deserialize(
        self, archive: InputArchive[Any], *, bbox: Box | None = None, **kwargs: Any
    ) -> MaskedImage:
        """Deserialize an image from an input archive.

        Parameters
        ----------
        archive
            Archive to read from.
        bbox
            Bounding box of a subimage to read instead.
        **kwargs
            Unsupported keyword arguments are accepted only to provide better
            error messages (raising
            `~tadpl.serialization.InvalidParameterError`).
        """
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for MaskedImage: {set(kwargs.keys())}.")
        masked_image, _ = self._deserialize_planes(archive, bbox=bbox)
        return masked_image

    def _deserialize_planes[K](
        self,
        archive: InputArchive[Any],
        *,
        bbox: Box | None = None,
        extra: Mapping[K, tuple[Sequence[ArrayReferenceModel | InlineArrayModel], Callable[[], Any]]]
        | None = None,
    ) -> tuple[MaskedImage, dict[K, Any]]:
        """Deserialize the masked image, along with extra reads that may run
        at the same time as the reads of its planes.

        Parameters
        ----------
        archive
            Archive to read from.
        bbox
            Bounding box of a subimage to read instead.
        extra
            Extra reads, each given as the models of the arrays it reads and
            a callable, taking no arguments, that returns what it read.  Each
            must follow the rules for tasks given to
            `.serialization.InputArchive.make_executor`.

        Returns
        -------
        masked_image
            The deserialized masked image.
        extra_results
            What each extra read returned, with the keys of ``extra``.
        """
        if extra is None:
            extra = {}
        # The planes are separate arrays, so an archive opened for
        # multithreaded reading can read them, and the arrays of the extra
        # reads, at the same time.
        arrays = [self.image.array_model, *self.mask.data, self.variance.array_model]
        for extra_arrays, _ in extra.values():
            arrays.extend(extra_arrays)
        with archive.make_executor(arrays, subset=bbox is not None) as executor:
            image = executor.submit([self.image.array_model], self.image.deserialize, archive, bbox=bbox)
            mask = executor.submit(self.mask.data, self.mask.deserialize, archive, bbox=bbox)
            variance = executor.submit(
                [self.variance.array_model], self.variance.deserialize, archive, bbox=bbox
            )
            extra_futures = {
                key: executor.submit(read_arrays, read) for key, (read_arrays, read) in extra.items()
            }
        sky_projection = self.sky_projection.deserialize(archive) if self.sky_projection is not None else None
        masked_image = MaskedImage(
            image.result(), mask=mask.result(), variance=variance.result(), sky_projection=sky_projection
        )._finish_deserialize(self)
        return masked_image, {key: future.result() for key, future in extra_futures.items()}

    def deserialize_component(self, component: str, archive: InputArchive[Any], **kwargs: Any) -> Any:
        if component in ("bbox", "unit") and kwargs:
            raise InvalidParameterError(
                f"Unrecognized parameters for MaskedImage.{component}: {set(kwargs.keys())}."
            )
        return super().deserialize_component(component, archive, **kwargs)
