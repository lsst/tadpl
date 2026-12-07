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

__all__ = (
    "annotate_errors",
    "assert_images_equal",
    "assert_masked_images_equal",
    "assert_masks_equal",
    "assert_psfs_equal",
    "assert_sky_projections_equal",
    "assert_values_equal",
    "check_archive_tree_class_invariants",
    "check_astropy_wcs_interface",
    "check_bounds_contains_broadcasting",
    "check_projection",
    "check_transform",
    "iter_concrete_archive_tree_subclasses",
)

import re
from abc import ABC, abstractmethod
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal, NoReturn, Self, cast

import astropy.time
import astropy.units as u
import astropy.wcs.wcsapi
import numpy as np
from astropy.coordinates import SkyCoord

from .._geom import XY, YX, Bounds
from .._image import Image
from .._mask import (
    Mask,
)
from .._masked_image import MaskedImage
from .._transforms import Frame, SkyFrame, SkyProjection, Transform
from ..psfs import PointSpreadFunction
from ..serialization import ArchiveTree

# The sky-to-pixel direction of a SkyProjection is a numerical AST inversion
# of the celestial projection, so it carries a small error floor (~1e-9 px).
# A relative-only tolerance collapses to exact equality at pixel coordinate
# zero, so comparisons that can include the origin need a small absolute pixel
# tolerance to avoid reporting that numerical noise as a difference.
_AST_INV_ATOL = 1e-7

# Relative tolerance for comparisons of AST-backed transforms and projections.
_AST_RTOL = 1e-9

# Default absolute tolerance for great-circle sky-coordinate comparisons, in
# the same order of magnitude as _AST_INV_ATOL (which is in pixels).  A
# nonzero default is important because sky coordinates can be near zero
# (e.g. RA/Dec ~ 0), where a relative tolerance provides no error floor.
_AST_SKY_ATOL = 1e-7 * u.deg


class _BaseCmpArg(ABC):
    """A helper base clas for `assert_values_equal` whose subclasses represent
    different types of comparisons.

    Parameters
    ----------
    value
        The coerced operand;  type is subclass-dependent..
    """

    def __init__(self, value: Any):
        self.value = value

    @property
    @abstractmethod
    def unit(self) -> u.UnitBase:
        raise NotImplementedError()

    def coerce_atol(self, atol: float | u.Quantity | astropy.time.TimeDelta) -> float:
        try:
            if isinstance(atol, astropy.time.TimeDelta):
                return atol.to_value(self.unit)
            if atol != 0.0:
                return u.Quantity(atol).to_value(self.unit)
            return 0.0
        except u.UnitConversionError as err:
            err.add_note("Invalid atol for these operands.")
            raise

    def get_nan_mask(self) -> np.ndarray:
        return np.isnan(np.asarray(self.value))

    @abstractmethod
    def get_separation(self, other: Self) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def find_mismatches(
        self,
        other: Self,
        *,
        rtol: float,
        atol_value: float,
        equal_nan: bool,
    ) -> np.ndarray | None:
        """Search for element-wise mismatches against ``other``.

        Each comparison family implements its own tolerance semantics.

        Parameters
        ----------
        other
            The other comparison argument.
        rtol
            Relative tolerance.
        atol_value
            Absolute tolerance, already coerced to this comparison's unit.
        equal_nan
            If `True`, treat NaN as equal to NaN wherever the operand can
            hold NaN.

        Returns
        -------
        mismatch : `numpy.ndarray` | None
            Boolean mask marking differing elements, or `None` if all
            elements agree within tolerance.
        """
        raise NotImplementedError()

    def report_mismatches(
        self,
        other: Self,
        a: Any,
        b: Any,
        mismatch: np.ndarray,
        label: str,
    ) -> NoReturn:
        """Raise an `AssertionError` reporting a computed mismatch.

        Parameters
        ----------
        other : _BaseCmpArg
            The other comparison argument.
        a
            First original operand; used for the scalar failure message.
        b
            Second original operand; used for the scalar failure message.
        mismatch
            Boolean mask marking differing elements, from `find_mismatches`.
        label
            Prefix prepended to the failure message.
        """
        n_mismatch = int(np.count_nonzero(mismatch))
        prefix = f"{label}: " if label else ""
        separation = self.get_separation(other)
        if mismatch.shape == ():
            raise AssertionError(f"{prefix}{a!r} != {b!r} (differ by {float(separation)}{self.unit})")
        nan_mismatch = int(np.count_nonzero(mismatch & (self.get_nan_mask() | other.get_nan_mask())))
        nan_str = f"; {nan_mismatch} NaN mismatches" if nan_mismatch else ""
        if np.isnan(separation).all():
            raise AssertionError(f"{prefix}{n_mismatch}/{mismatch.size} values differ{nan_str}")
        maxdiff = float(np.nanmax(separation))
        # Convert to plain ints so the index prints as e.g. (2198,)
        # rather than (np.int64(2198),).
        loc = tuple(int(i) for i in np.unravel_index(np.nanargmax(separation), separation.shape))
        raise AssertionError(
            f"{prefix}{n_mismatch}/{mismatch.size} values differ; "
            f"max abs diff {maxdiff}{self.unit} at index {loc} {nan_str}"
        )


class _QuantityCmpArg(_BaseCmpArg):
    """Direct comparison of (possibly dimensionless)
    `astropy.units.Quantity` instances, used for all non-separation
    floating-point comparisons.
    """

    value: u.Quantity

    @property
    def unit(self) -> u.UnitBase:
        return self.value.unit

    def get_separation(self, other: Self) -> np.ndarray:
        a_vals = self.value.to_value(self.unit)
        b_vals = other.value.to_value(self.unit)
        return np.abs(a_vals - b_vals)

    def find_mismatches(
        self,
        other: Self,
        *,
        rtol: float,
        atol_value: float,
        equal_nan: bool,
    ) -> np.ndarray | None:
        a_vals = self.value.to_value(self.unit)
        b_vals = other.value.to_value(self.unit)
        mismatch = ~np.isclose(a_vals, b_vals, rtol=rtol, atol=atol_value, equal_nan=equal_nan)
        return mismatch if np.any(mismatch) else None


class _SeparationCmpArg(_BaseCmpArg):
    """A base class for operands compared through a pairwise separation.

    ``rtol`` is meaningless and must be zero for these comparisons.
    """

    @property
    @abstractmethod
    def unit(self) -> u.UnitBase:
        raise NotImplementedError

    def find_mismatches(
        self,
        other: Self,
        *,
        rtol: float,
        atol_value: float,
        equal_nan: bool,
    ) -> np.ndarray | None:
        if rtol != 0.0:
            raise ValueError(f"rtol is meaningless for separations; use atol (in {self.unit}) instead.")
        # A NaN separation (from a NaN operand element) fails the ``<=``
        # test and so counts as a mismatch unless equal_nan clears it.
        separation = np.asarray(self.get_separation(other))
        mismatch = np.logical_not(separation <= atol_value)
        if equal_nan:
            mismatch = mismatch & ~(self.get_nan_mask() & other.get_nan_mask())
        return mismatch if np.any(mismatch) else None


class _TimeCmpArg(_SeparationCmpArg):
    value: astropy.time.Time

    @property
    def unit(self) -> u.UnitBase:
        return u.s

    def get_separation(self, other: Self) -> np.ndarray:
        return np.abs((self.value - other.value).sec)

    def get_nan_mask(self) -> np.ndarray:
        # astropy.time.Time rejects non-finite values at construction.
        return np.zeros(self.value.shape, dtype=bool)


class _SkyCoordCmpArg(_SeparationCmpArg):
    value: SkyCoord

    @property
    def unit(self) -> u.UnitBase:
        return u.arcsec

    def get_separation(self, other: Self) -> np.ndarray:
        return self.value.separation(other.value).to_value(self.unit)

    def get_nan_mask(self) -> np.ndarray:
        # A coordinate counts as NaN only when *both* components are NaN;
        # a half-NaN coordinate is a difference to report, not a NaN match.
        return np.isnan(self.value.ra) & np.isnan(self.value.dec)


class _WrappedAngleCmpArg(_SeparationCmpArg):
    value: u.Quantity

    @property
    def unit(self) -> u.UnitBase:
        return u.rad

    def get_separation(self, other: Self) -> np.ndarray:
        a_rad = np.asarray(self.value.to_value(u.rad))
        b_rad = np.asarray(other.value.to_value(u.rad))
        return np.abs((a_rad - b_rad + np.pi) % (2.0 * np.pi) - np.pi)


def _classify_operand(arg: Any, *, wrap_angles: bool = False) -> _BaseCmpArg | None:
    """Coerce one comparison operand into its comparison-argument wrapper.

    Parameters
    ----------
    arg
        Operand to classify.
    wrap_angles
        If `True`, ``arg`` must be an angular `~astropy.units.Quantity` and
        is classified for wrapped-angle comparison.

    Returns
    -------
    cmp_arg : _BaseCmpArg | None
        Wrapper selecting the comparison space for ``arg``, or `None` for
        operands that cannot hold floating-point values (integers, bools,
        strings); those are compared exactly by the driver.
    """
    if wrap_angles:
        return _WrappedAngleCmpArg(u.Quantity(arg).to(u.rad))
    match arg:
        case astropy.time.Time():
            return _TimeCmpArg(arg)
        case astropy.time.TimeDelta():
            return _QuantityCmpArg(arg.to(u.s))
        case SkyCoord():
            return _SkyCoordCmpArg(arg)
        case u.Quantity():
            if arg.dtype.kind not in "fc":
                # Coerce integer Quantities to floating point.
                arg = arg.astype(float)
            return _QuantityCmpArg(arg)
    arg = np.asarray(arg)
    if arg.dtype.kind not in "fc":
        return None
    return _QuantityCmpArg(u.Quantity(arg))


def assert_values_equal(
    a: (np.ndarray | u.Quantity | float | astropy.time.Time | astropy.time.TimeDelta | SkyCoord),
    b: (np.ndarray | u.Quantity | float | astropy.time.Time | astropy.time.TimeDelta | SkyCoord),
    *,
    rtol: float = 0.0,
    atol: float | u.Quantity | astropy.time.TimeDelta = 0.0,
    equal_nan: bool = True,
    label: str = "",
    wrap_angles: bool = False,
) -> None:
    """Assert that two arrays, quantities, floats, astropy times, or sky
    coordinates are equal or close.

    On mismatch this raises an `AssertionError` with a concise report (count,
    max absolute difference, location, NaN-mismatch count) rather than dumping
    the arrays.  Exact (non-floating-point) mismatches instead report through
    `numpy.testing.assert_array_equal`.

    Both operands must be of the same kind: both floating-point numeric
    (bare or as `~astropy.units.Quantity` or `~astropy.time.TimeDelta`),
    or both the same astropy type (`~astropy.time.Time` or
    `astropy.coordinates.SkyCoord`).
    Operands that cannot hold floating-point values (integers, bools,
    strings) are compared exactly, with no tolerance or NaN semantics.
    Tolerances never have their units guessed: a bare-float ``atol`` is
    only valid for dimensionless operands, and for unitful operands only
    exactly ``0.0`` (which is unit-independent) is accepted without units.

    Parameters
    ----------
    a
        First value to compare.
    b
        Second value to compare.
    rtol
        Relative tolerance, applied to the operand magnitudes.  Must be zero
        for comparisons of separations.
    atol
        Absolute tolerance.  For dimensionless operands, a bare float.  For
        unitful operands, a `~astropy.units.Quantity` with units compatible
        with ``a``, or exactly ``0.0``.
    equal_nan
        If `True`, treat NaN as equal to NaN. A `astropy.coordinates.SkyCoord`
        element counts as NaN only when both of its coordinates are NaN.
    label
        Prefix prepended to the failure message.
    wrap_angles
        If `True`, compare ``a`` and ``b`` (angular quantities) modulo 2 pi.
    """
    a_arg = _classify_operand(a, wrap_angles=wrap_angles)
    b_arg = _classify_operand(b, wrap_angles=wrap_angles)
    if type(a_arg) is not type(b_arg):
        raise TypeError(f"cannot compare {type(a).__name__} with {type(b).__name__}")
    if a_arg is None or b_arg is None:
        # The type check above means both are None: exact comparison of
        # operands that cannot hold floating-point values.
        if rtol != 0.0 or atol != 0.0:
            raise ValueError("rtol and atol are only supported for floating-point operands.")
        np.testing.assert_array_equal(
            np.asarray(a),
            np.asarray(b),
            strict=True,
            err_msg=f"{label}: arrays are not equal." if label else "",
        )
        return
    atol_value = a_arg.coerce_atol(atol)
    if a_arg.value.shape != b_arg.value.shape:
        raise AssertionError(f"{label}: shape {a_arg.value.shape} != {b_arg.value.shape}")
    mismatch = a_arg.find_mismatches(b_arg, rtol=rtol, atol_value=atol_value, equal_nan=equal_nan)
    if mismatch is not None:
        a_arg.report_mismatches(b_arg, a, b, mismatch, label)


@contextmanager
def annotate_errors(note: str) -> Generator[None]:
    """Attach a note to any exception raised in the block.

    Parameters
    ----------
    note
        Note to attach on failure.
    """
    try:
        yield
    except Exception as err:
        err.add_note(note)
        raise


def assert_images_equal(
    a: Image,
    b: Image,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    expect_view: bool | Literal["array"] | None = None,
) -> None:
    """Assert that two images are equal or nearly equal.

    Parameters
    ----------
    a
        First image to compare.
    b
        Second image to compare.
    rtol
        Relative tolerance for the pixel comparison.
    atol
        Absolute tolerance for the pixel comparison.
    expect_view
        If not `None`, also assert whether ``b`` shares memory with ``a``
        (i.e. is a view); ``"array"`` checks only the pixel arrays.
    """
    assert a.bbox == b.bbox
    assert a.unit == b.unit
    assert_sky_projections_equal(a.sky_projection, b.sky_projection)
    if expect_view is not None:
        assert np.may_share_memory(a.array, b.array) == bool(expect_view)
        if expect_view == "array":
            assert a.metadata.native == b.metadata.native
        else:
            assert (a._metadata is b._metadata) == expect_view
    if not expect_view:
        assert_values_equal(a.array, b.array, atol=atol, rtol=rtol)
        assert a.metadata.native == b.metadata.native


def _note_mask_difference(
    err: AssertionError, a: Mask, b: Mask, *, label: str, names: Mapping[str, str] | None = None
) -> None:
    """Embed a plane-by-plane `Mask.compare` summary as a note on ``err``.

    Parameters
    ----------
    err
        Exception to attach the summary to.
    a
        First mask compared.
    b
        Second mask compared.
    label
        Prefix for the failure message.
    names
        Optional mapping from mask-plane names used by ``a`` and ``b`` to
        names to display in the summary (e.g. the legacy names, when
        comparing against legacy code).
    """
    diff = a.compare(b)
    if not diff:
        return
    shown = names or {}
    summary = "\n".join(
        f"{label}[{shown.get(name, name)}]: +{added} -{removed}" for name, (added, removed) in diff.items()
    )
    err.add_note(summary)


def assert_masks_equal(a: Mask, b: Mask) -> None:
    """Assert that two masks are equal or nearly equal.

    Parameters
    ----------
    a
        First mask to compare.
    b
        Second mask to compare.
    """
    assert a.bbox == b.bbox
    assert a.schema == b.schema
    assert a.metadata.native == b.metadata.native
    assert_sky_projections_equal(a.sky_projection, b.sky_projection)
    try:
        assert_values_equal(a.array, b.array, label="mask")
    except AssertionError as err:
        _note_mask_difference(err, a, b, label="mask")
        raise


def assert_masked_images_equal(
    a: MaskedImage,
    b: MaskedImage,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    expect_view: bool | None = None,
) -> None:
    """Assert that two masked images are equal or nearly equal.

    Parameters
    ----------
    a
        First masked image to compare.
    b
        Second masked image to compare.
    rtol
        Relative tolerance for the pixel comparison.
    atol
        Absolute tolerance for the pixel comparison.
    expect_view
        If not `None`, also assert whether ``b`` shares memory with ``a``
        (i.e. is a view).
    """
    assert a.metadata.native == b.metadata.native
    assert_sky_projections_equal(a.sky_projection, b.sky_projection)
    assert_images_equal(a.image, b.image, rtol=rtol, atol=atol, expect_view=expect_view)
    assert_masks_equal(a.mask, b.mask)
    assert_images_equal(a.variance, b.variance, rtol=rtol, atol=atol, expect_view=expect_view)


def assert_psfs_equal(
    psf1: PointSpreadFunction,
    psf2: PointSpreadFunction,
    points: YX[np.ndarray] | XY[np.ndarray] | None = None,
) -> int:
    """Compare two PSF objets.

    Parameters
    ----------
    psf1
        Point-spread function to test.
    psf2
        The other point-spread function to test.
    points
        Points to evaluate the PSFs at. If not provided, the intersection of
        the PSF bounding boxes are used to generate points on a grid.

    Returns
    -------
    `int`
        The number of points actually tested.
    """
    if points is None:
        points = psf1.bounds.bbox.intersection(psf2.bounds.bbox).meshgrid(3).map(np.ravel)

    assert psf1.kernel_bbox == psf2.kernel_bbox

    n_points_tested: int = 0
    for x, y in zip(points.x, points.y):
        # The two PSFs must agree on which points fall inside their input
        # domain.  Querying ``.contains`` directly (rather than relying on
        # ``compute_kernel_image`` to raise) makes this test tolerant of
        # implementations that do not raise on out-of-domain points -- in
        # particular ``CellPointSpreadFunction``, where evaluating in a
        # missing cell does not always raise ``BoundsError``.
        contains1 = psf1.bounds.contains(x=x, y=y)
        contains2 = psf2.bounds.contains(x=x, y=y)
        assert contains1 == contains2, (
            f"PSFs disagree on whether ({x}, {y}) is in-bounds: psf1={contains1}, psf2={contains2}"
        )
        if not contains1:
            continue
        assert psf1.compute_kernel_image(x=x, y=y) == psf2.compute_kernel_image(x=x, y=y)
        assert psf1.compute_stellar_bbox(x=x, y=y) == psf2.compute_stellar_bbox(x=x, y=y)
        assert psf1.compute_stellar_image(x=x, y=y) == psf2.compute_stellar_image(x=x, y=y)
        n_points_tested += 1
    return n_points_tested


def check_transform[I: Frame, O: Frame](
    transform: Transform[I, O],
    input_xy: XY[np.ndarray],
    output_xy: XY[np.ndarray],
    in_frame: Frame,
    out_frame: Frame,
    *,
    check_inverted: bool = True,
    in_atol: u.Quantity | float | None = None,
    out_atol: u.Quantity | float | None = None,
    angle_wrapped: bool = False,
) -> None:
    """Test Transform against known arrays of input and output points.

    Parameters
    ----------
    transform
        Transform to test.
    input_xy
        Arrays of input points.
    output_xy
        Arrays of output points.
    in_frame
        Expected input frame.
    out_frame
        Expected output frame.
    check_inverted
        If `True`, recurse (once) to test the inverse transform.
    in_atol
        Expected absolute precision of input points.
    out_atol
        Expected absolute precision of output points.
    angle_wrapped
        If `True`, treat comparisons on sky-coordinate axes (as determined
        by the frames) as angles modulo 2 pi, so differences that cross
        zero or 360 degrees compare correctly.
    """
    assert transform.in_frame == in_frame
    assert transform.out_frame == out_frame
    in_atol = 0.0 if in_atol is None else in_atol
    out_atol = 0.0 if out_atol is None else out_atol
    in_atol_v = in_atol.to_value(in_frame.unit) if isinstance(in_atol, u.Quantity) else float(in_atol)
    out_atol_v = out_atol.to_value(out_frame.unit) if isinstance(out_atol, u.Quantity) else float(out_atol)
    out_wrapped = angle_wrapped and out_frame == SkyFrame.ICRS
    in_wrapped = angle_wrapped and in_frame == SkyFrame.ICRS

    def assert_close(
        test: np.ndarray | float | u.Quantity,
        expected: np.ndarray | float | u.Quantity,
        atol: float | u.Quantity,
        *,
        wrapped: bool,
    ) -> None:
        """Compare one axis, wrap-aware if that axis is a sky angle.

        Parameters
        ----------
        test
            Values to test.
        expected
            Expected values.
        atol
            Absolute tolerance, in the units the values are expressed in.
        wrapped
            If `True`, treat the values as angles modulo 2 pi (radians).
        """
        if not wrapped:
            assert_values_equal(test, expected, atol=atol, rtol=_AST_RTOL)
            return
        test_values = np.asarray(getattr(test, "value", test))
        expected_values = np.asarray(getattr(expected, "value", expected))
        atol_rad = atol.to_value(u.rad) if isinstance(atol, u.Quantity) else float(atol)
        assert_values_equal(
            test_values * u.rad,
            expected_values * u.rad,
            atol=atol_rad * u.rad,
            equal_nan=False,
            wrap_angles=True,
        )

    # Test array interfaces.
    test_output_xy = transform.apply_forward(x=input_xy.x, y=input_xy.y)
    assert_close(test_output_xy.x, output_xy.x, out_atol_v, wrapped=out_wrapped)
    assert_close(test_output_xy.y, output_xy.y, out_atol_v, wrapped=out_wrapped)
    test_input_xy = transform.apply_inverse(x=output_xy.x, y=output_xy.y)
    assert_close(test_input_xy.x, input_xy.x, in_atol_v, wrapped=in_wrapped)
    assert_close(test_input_xy.y, input_xy.y, in_atol_v, wrapped=in_wrapped)
    # Test scalar interfaces with numpy scalars.
    for input_x, input_y, output_x, output_y in zip(input_xy.x, input_xy.y, output_xy.x, output_xy.y):
        forward_xy = transform.apply_forward(x=input_x, y=input_y)
        assert_close(forward_xy.x, output_x, out_atol_v, wrapped=out_wrapped)
        assert_close(forward_xy.y, output_y, out_atol_v, wrapped=out_wrapped)
        inverse_xy = transform.apply_inverse(x=output_x, y=output_y)
        assert_close(inverse_xy.x, input_x, in_atol_v, wrapped=in_wrapped)
        assert_close(inverse_xy.y, input_y, in_atol_v, wrapped=in_wrapped)
    # Test quantity array interfaces.
    input_q_xy = XY(x=input_xy.x * transform.in_frame.unit, y=input_xy.y * transform.in_frame.unit)
    output_q_xy = XY(x=output_xy.x * transform.out_frame.unit, y=output_xy.y * transform.out_frame.unit)
    test_output_q_xy = transform.apply_forward_q(x=input_q_xy.x, y=input_q_xy.y)
    assert_close(test_output_q_xy.x, output_q_xy.x, out_atol, wrapped=out_wrapped)
    assert_close(test_output_q_xy.y, output_q_xy.y, out_atol, wrapped=out_wrapped)
    test_input_q_xy = transform.apply_inverse_q(x=output_q_xy.x, y=output_q_xy.y)
    assert_close(test_input_q_xy.x, input_q_xy.x, in_atol, wrapped=in_wrapped)
    assert_close(test_input_q_xy.y, input_q_xy.y, in_atol, wrapped=in_wrapped)
    # Test quantity scalar interfaces.
    for input_q_x, input_q_y, output_q_x, output_q_y in zip(
        input_q_xy.x, input_q_xy.y, output_q_xy.x, output_q_xy.y
    ):
        forward_q_xy = transform.apply_forward_q(x=input_q_x, y=input_q_y)
        assert_close(forward_q_xy.x, output_q_x, out_atol, wrapped=out_wrapped)
        assert_close(forward_q_xy.y, output_q_y, out_atol, wrapped=out_wrapped)
        inverse_q_xy = transform.apply_inverse_q(x=output_q_x, y=output_q_y)
        assert_close(inverse_q_xy.x, input_q_x, in_atol, wrapped=in_wrapped)
        assert_close(inverse_q_xy.y, input_q_y, in_atol, wrapped=in_wrapped)
    if check_inverted:
        # Test the inverse transform.
        check_transform(
            transform.inverted(),
            output_xy,
            input_xy,
            out_frame,
            in_frame,
            check_inverted=False,
            out_atol=in_atol,
            in_atol=out_atol,
            angle_wrapped=angle_wrapped,
        )


def check_projection[P: Frame](
    sky_projection: SkyProjection[P],
    pixel_xy: XY[np.ndarray],
    sky_coords: SkyCoord,
    pixel_frame: Frame,
    *,
    pixel_atol: float | None = None,
    sky_atol: u.Quantity | None = None,
) -> None:
    """Test a `.SkyProjection` instance against known arrays of pixel and sky
    coordinates.

    Parameters
    ----------
    sky_projection
        Projection to test.
    pixel_xy
        Arrays of pixel coordinates.
    sky_coords
        Corresponding sky coordinates.
    pixel_frame
        Expected pixel frame.
    pixel_atol
        Expected absolute precision of pixel points.
    sky_atol
        Expected absolute precision of sky coordinates, as a maximum
        great-circle separation.
    """
    assert sky_projection.pixel_frame == pixel_frame
    assert sky_projection.sky_frame == SkyFrame.ICRS
    sky_atol = _AST_SKY_ATOL if sky_atol is None else u.Quantity(sky_atol)
    pixel_atol = 0.0 if pixel_atol is None else pixel_atol
    pixel_atol_q = pixel_atol * u.pix
    # Test array interfaces.
    test_pixel_xy = cast(XY[np.ndarray], sky_projection.sky_to_pixel(sky_coords))
    assert_values_equal(test_pixel_xy.x, pixel_xy.x, atol=pixel_atol, rtol=_AST_RTOL)
    assert_values_equal(test_pixel_xy.y, pixel_xy.y, atol=pixel_atol, rtol=_AST_RTOL)
    test_sky_astropy = sky_projection.pixel_to_sky(x=pixel_xy.x, y=pixel_xy.y)
    assert_values_equal(test_sky_astropy, sky_coords, atol=sky_atol, label="pixel_to_sky")
    # Test scalar interfaces.
    for pixel_x, pixel_y, sky_single in zip(pixel_xy.x, pixel_xy.y, sky_coords):
        assert_values_equal(
            sky_projection.sky_to_pixel(sky_single).x, pixel_x, atol=pixel_atol, rtol=_AST_RTOL
        )
        assert_values_equal(
            sky_projection.sky_to_pixel(sky_single).y, pixel_y, atol=pixel_atol, rtol=_AST_RTOL
        )
        test_sky_single = sky_projection.pixel_to_sky(x=pixel_x, y=pixel_y)
        assert_values_equal(test_sky_single, sky_single, atol=sky_atol, label="pixel_to_sky")
    # Test the underlying Transform object.
    sky_xy = XY(x=sky_coords.ra.to_value(u.rad), y=sky_coords.dec.to_value(u.rad))
    check_transform(
        sky_projection.pixel_to_sky_transform,
        pixel_xy,
        sky_xy,
        pixel_frame,
        SkyFrame.ICRS,
        check_inverted=False,
        in_atol=pixel_atol_q,
        out_atol=sky_atol,
        angle_wrapped=True,
    )
    check_transform(
        sky_projection.sky_to_pixel_transform,
        sky_xy,
        pixel_xy,
        SkyFrame.ICRS,
        pixel_frame,
        check_inverted=False,
        in_atol=sky_atol,
        out_atol=pixel_atol_q,
        angle_wrapped=True,
    )
    # Test the Astropy interface adapter.
    check_astropy_wcs_interface(
        sky_projection.as_astropy(), pixel_xy, sky_coords, pixel_atol=pixel_atol, sky_atol=sky_atol
    )


def assert_sky_projections_equal(
    a: SkyProjection[Any] | None,
    b: SkyProjection[Any] | None,
    expect_identity: bool | None = None,
) -> None:
    """Test that two `.SkyProjection` instances are equivalent.

    Parameters
    ----------
    a
        First sky projection to compare.
    b
        Second sky projection to compare.
    expect_identity
        If not `None`, assert whether ``a`` and ``b`` are the same object.
    """
    if a is None and b is None:
        return
    assert a is not None
    assert b is not None
    match expect_identity:
        case True:
            assert a is b
            return
        case False:
            assert a is not b
        case None if a is b:
            return
    assert a == b


def check_astropy_wcs_interface(
    wcs: astropy.wcs.wcsapi.BaseHighLevelWCS,
    pixel_xy: XY[np.ndarray],
    sky_coords: SkyCoord,
    *,
    pixel_atol: float | None = None,
    sky_atol: u.Quantity | None = None,
) -> None:
    """Test an Astropy WCS instance against known arrays of pixel and
    sky coordinates.

    Parameters
    ----------
    wcs
        Astropy WCS object to test.
    pixel_xy
        Arrays of pixel coordinates.
    sky_coords
        Corresponding sky coordinates.
    pixel_atol
        Expected absolute precision of pixel points.
    sky_atol
        Expected absolute precision of sky coordinates, as a maximum
        great-circle separation.
    """
    pixel_atol = 0.0 if pixel_atol is None else pixel_atol
    sky_atol = _AST_SKY_ATOL if sky_atol is None else u.Quantity(sky_atol)
    test_x, test_y = wcs.world_to_pixel(sky_coords)
    assert_values_equal(test_x, pixel_xy.x, atol=pixel_atol, rtol=_AST_RTOL)
    assert_values_equal(test_y, pixel_xy.y, atol=pixel_atol, rtol=_AST_RTOL)
    test_sky_coords = wcs.pixel_to_world(pixel_xy.x, pixel_xy.y)
    assert_values_equal(test_sky_coords, sky_coords, atol=sky_atol, label="pixel_to_world")


def iter_concrete_archive_tree_subclasses() -> Iterator[type[ArchiveTree]]:
    """Yield every importable concrete `.serialization.ArchiveTree` subclass.

    Walks the ``ArchiveTree.__subclasses__()`` tree, skipping abstract
    classes.  Importing this module already imports every ``tadpl``
    module that defines a subclass, so the tree is fully populated by the time
    this is called.

    This discovery is deliberately separate from
    `check_archive_tree_class_invariants` so that the per-class check stays
    usable on a single class even if this metaprogramming is removed later.
    """
    seen: set[type] = set()
    stack: list[type] = [ArchiveTree]
    while stack:
        kls = stack.pop()
        sub: type
        for sub in kls.__subclasses__():
            if sub in seen:
                continue
            seen.add(sub)
            stack.append(sub)
            if not getattr(sub, "__abstractmethods__", None):
                yield sub


def check_bounds_contains_broadcasting(bounds: Bounds) -> None:
    """Verify that `~tadpl.Bounds.contains` accepts array-like inputs.

    Uses the scalar overload as the reference and checks that 1-D arrays,
    list inputs, mixed scalar-plus-array inputs, 2-D broadcast inputs, and
    `.XY` / `.YX` positional-argument forms all produce results consistent
    with calling the scalar overload on each ``(x, y)`` pair individually.

    Parameters
    ----------
    bounds
        The `~tadpl.Bounds` implementation to exercise.
    """
    bbox = bounds.bbox
    # One point outside each boundary, one on each boundary, one in the
    # interior.  The boundary points (start and stop) straddle inside/outside
    # (start is inside, stop is outside) so we are guaranteed a mix of True
    # and False results without hard-coding expected values.
    ys = np.array(
        [
            bbox.y.start - 1,
            bbox.y.start,
            (bbox.y.start + bbox.y.stop) // 2,
            bbox.y.stop,
        ]
    )
    xs = np.array(
        [
            bbox.x.start - 1,
            bbox.x.start,
            (bbox.x.start + bbox.x.stop) // 2,
            bbox.x.stop,
        ]
    )
    # 2-D reference: expected[i, j] == contains(x=xs[j], y=ys[i]).
    expected = np.array(
        [[bounds.contains(x=int(xi), y=int(yi)) for xi in xs] for yi in ys],
        dtype=bool,
    )
    # 1-D ndarray (diagonal pairs).
    assert_values_equal(
        bounds.contains(x=xs, y=ys),
        np.diagonal(expected),
        label="bounds.contains",
    )
    # list inputs (array-like).
    assert_values_equal(
        bounds.contains(x=xs.tolist(), y=ys.tolist()),
        np.diagonal(expected),
        label="bounds.contains",
    )
    # Mixed: scalar y, 1-D array x — produces a 1-D result.
    fixed_yi = 1  # index into ys; ys[1] == bbox.y.start (on the boundary)
    assert_values_equal(
        bounds.contains(x=xs, y=int(ys[fixed_yi])),
        expected[fixed_yi, :],
        label="bounds.contains",
    )
    # Mixed: 1-D array y, scalar x.
    fixed_xi = 1  # index into xs; xs[1] == bbox.x.start (on the boundary)
    assert_values_equal(
        bounds.contains(x=int(xs[fixed_xi]), y=ys),
        expected[:, fixed_xi],
        label="bounds.contains",
    )
    # Float scalars: results must match the int-scalar reference.
    assert bounds.contains(x=float(xs[fixed_xi]), y=float(ys[fixed_yi])) == expected[fixed_yi, fixed_xi]
    # XY / YX scalar: results must match the keyword-scalar reference.
    assert bounds.contains(XY(x=int(xs[fixed_xi]), y=int(ys[fixed_yi]))) == expected[fixed_yi, fixed_xi]
    assert bounds.contains(YX(y=int(ys[fixed_yi]), x=int(xs[fixed_xi]))) == expected[fixed_yi, fixed_xi]
    # XY / YX array: results must match the 1-D ndarray reference.
    assert_values_equal(bounds.contains(XY(x=xs, y=ys)), np.diagonal(expected), label="bounds.contains")
    assert_values_equal(bounds.contains(YX(y=ys, x=xs)), np.diagonal(expected), label="bounds.contains")
    # 2-D broadcast: y shape (N, 1) × x shape (1, M) → (N, M).
    assert_values_equal(
        bounds.contains(x=xs.reshape(1, -1), y=ys.reshape(-1, 1)),
        expected,
        label="bounds.contains",
    )


def check_archive_tree_class_invariants(tree_type: type[ArchiveTree]) -> None:
    """Assert that one concrete `.serialization.ArchiveTree` subclass declares
    well-formed schema-version constants and an in-memory type.

    Checks that ``SCHEMA_NAME``, ``SCHEMA_VERSION``, ``MIN_READ_VERSION`` and
    ``PUBLIC_TYPE`` are present and well-typed, that the version is
    ``major.minor.patch``, and that ``MIN_READ_VERSION`` does not exceed the
    schema major.

    Parameters
    ----------
    tree_type
        The concrete `.serialization.ArchiveTree` subclass to check.
    """
    assert hasattr(tree_type, "SCHEMA_NAME"), f"{tree_type.__name__} lacks SCHEMA_NAME"
    assert hasattr(tree_type, "SCHEMA_VERSION"), f"{tree_type.__name__} lacks SCHEMA_VERSION"
    assert hasattr(tree_type, "MIN_READ_VERSION"), f"{tree_type.__name__} lacks MIN_READ_VERSION"
    assert hasattr(tree_type, "PUBLIC_TYPE"), f"{tree_type.__name__} lacks PUBLIC_TYPE"
    assert isinstance(tree_type.SCHEMA_NAME, str)
    assert len(tree_type.SCHEMA_NAME) > 0
    # Allow an optional PEP 440 development-release suffix (e.g. 1.0.0.dev0)
    # for schemas still in development.
    assert re.fullmatch(r"^\d+\.\d+\.\d+(\.dev\d+)?$", tree_type.SCHEMA_VERSION)
    assert isinstance(tree_type.MIN_READ_VERSION, int)
    assert tree_type.MIN_READ_VERSION >= 1
    assert isinstance(tree_type.PUBLIC_TYPE, type)
    major = int(tree_type.SCHEMA_VERSION.split(".")[0])
    assert tree_type.MIN_READ_VERSION <= major
