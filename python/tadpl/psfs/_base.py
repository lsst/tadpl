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

__all__ = ("BadKernelError", "PointSpreadFunction")

from abc import ABC, abstractmethod
from typing import Any, final

from .._geom import Bounds, Box
from .._image import Image
from ..describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField


class BadKernelError(ValueError):
    """Exception raised when the PSF model at a position is clearly invalid
    (e.g. has negative or non-finite total flux).
    """


class PointSpreadFunction(DescribableMixin, ABC):
    """Base class for point-spread function models."""

    @property
    @abstractmethod
    def bounds(self) -> Bounds:
        """The region where this PSF model is valid.

        Models are not required to raise when evaluated out-of-bounds, but
        should not be expected to perform well when they are.
        """
        raise NotImplementedError()

    @property
    @abstractmethod
    def kernel_bbox(self) -> Box:
        """Bounding box of all images returned by `compute_kernel_image`."""
        raise NotImplementedError()

    @abstractmethod
    def compute_kernel_image(self, *, x: float, y: float) -> Image:
        """Evaluate the PSF model into an image suitable for convolution.

        Parameters
        ----------
        x
            Column position coordinate to evaluate at.
        y
            Row position coordinate to evaluate at.

        Returns
        -------
        `~tadpl.Image`
            An image of the PSF, centered on the center of the center pixel,
            which is defined to be ``(0, 0)`` by the image's origin.

        Raises
        ------
        BadKernelError
            Raised when the evaluation is known to be bad from its properties.
        """
        raise NotImplementedError()

    @abstractmethod
    def compute_stellar_image(self, *, x: float, y: float) -> Image:
        """Evaluate the PSF model into an image suitable for comparison with
        the image of an astrophysical point source.

        Parameters
        ----------
        x
            Column position coordinate to evaluate at.
        y
            Row position coordinate to evaluate at.

        Returns
        -------
        `~tadpl.Image`
            An image of the PSF, centered on the given coordinates, just like
            the postage stamp of a star would be.

        Raises
        ------
        BadKernelError
            Raised when the evaluation is known to be bad from its properties.
        """
        raise NotImplementedError()

    @final
    def compute_stellar_bbox(self, *, x: float, y: float) -> Box:
        """Return the bounding box of the image that would be returned by
        `compute_stellar_image`.

        Parameters
        ----------
        x
            Column position coordinate to evaluate at.
        y
            Row position coordinate to evaluate at.

        Returns
        -------
        `~tadpl.Box`
            The bounding box of the image that would be returned by
            `compute_stellar_image` at the given point.

        Notes
        -----
        Subclasses may not override this method, and must ensure
        `compute_stellar_image` is consistent with it; this guarantees that
        all PSF models have the same rounding behavior.
        """
        return Box.centered_at(x=x, y=y, shape=self.kernel_bbox.shape)

    @classmethod
    def from_legacy(cls, legacy_psf: Any, bounds: Bounds) -> PointSpreadFunction:
        """Make a PSF object from a legacy `lsst.afw.detection.Psf` instance.

        Parameters
        ----------
        legacy_psf
            Legacy PSF object.
        bounds
            The region where this PSF model is valid.

        Returns
        -------
        `~tadpl.psfs.PointSpreadFunction`
            The converted PSF object.

        Notes
        -----
        This base class method is a factory dispatch function that
        automatically selects the right
        `~tadpl.psfs.PointSpreadFunction` subclass to use.  When that is
        already known, a subclass `from_legacy` method can be called instead.
        """
        from lsst.afw.detection import GaussianPsf, Psf
        from lsst.cell_coadds import StitchedPsf
        from lsst.meas.extensions.piff.piffPsf import PiffPsf

        # The classes for a StitchedPsf and for an afw PSF that has no
        # equivalent in this package are defined by lsst.images, which is
        # built on this package and so cannot be imported at module scope.
        match legacy_psf:
            case PiffPsf():
                from ._piff import PiffWrapper

                return PiffWrapper.from_legacy(legacy_psf, bounds)
            case StitchedPsf():
                from lsst.images.cells import CellPointSpreadFunction

                return CellPointSpreadFunction.from_legacy(legacy_psf, bounds)
            case GaussianPsf():
                from ._gaussian import GaussianPointSpreadFunction

                return GaussianPointSpreadFunction.from_legacy(legacy_psf, bounds)
            case Psf():
                from lsst.images.psfs import LegacyPointSpreadFunction

                return LegacyPointSpreadFunction.from_legacy(legacy_psf, bounds)
            case _:
                raise TypeError(f"{type(legacy_psf).__name__!r} is not a recognized legacy PSF type.")

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this PSF.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return Report(
            type_name=type(self).__name__,
            summary=f"{type(self).__name__} over {self.bounds}",
            fields=[
                ReportField(label="bounds", value=self.bounds, role=FieldRole.DERIVED),
                ReportField(label="kernel_bbox", value=self.kernel_bbox, role=FieldRole.DERIVED),
            ],
        )

    def to_legacy(self) -> Any:
        """Convert to a legacy `lsst.afw.detection.Psf`, if possible."""
        raise NotImplementedError("This PSF does not support conversion to lsst.afw.detection.Psf.")
