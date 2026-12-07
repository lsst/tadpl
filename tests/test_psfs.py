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

import warnings
from pathlib import Path

import numpy as np
import pytest

from tadpl import Box, Image
from tadpl.describe import DescribableMixin, Report
from tadpl.psfs import GaussianPointSpreadFunction, PiffWrapper, PointSpreadFunction
from tadpl.psfs._piff import PiffObjectModel, _ArchivePiffReader, _ArchivePiffWriter
from tadpl.serialization import read_archive
from tadpl.tests import (
    RoundtripFits,
    RoundtripJson,
    RoundtripNdf,
    assert_psfs_equal,
    current_fixture_path,
)

try:
    import h5py  # noqa: F401

    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False


skip_no_h5py = pytest.mark.skipif(not HAVE_H5PY, reason="h5py is not installed")

FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"


def test_gaussian_psf_repr_pinned() -> None:
    """GaussianPointSpreadFunction repr matches its documented form."""
    psf = GaussianPointSpreadFunction(2.5, bounds=Box.factory[0:10, 0:10], stamp_size=21)
    assert repr(psf) == f"GaussianPointSpreadFunction(2.5, stamp_size=21, bounds={psf.bounds!r})"


def test_gaussian_psf_describe() -> None:
    """GaussianPointSpreadFunction._describe returns a Report."""
    psf = GaussianPointSpreadFunction(2.5, bounds=Box.factory[0:10, 0:10], stamp_size=21)
    assert isinstance(psf, DescribableMixin)
    report = psf._describe()
    assert isinstance(report, Report)
    assert report.type_name == "GaussianPointSpreadFunction"
    labels = {f.label for f in report.fields}
    assert "sigma" in labels
    assert "stamp_size" in labels
    assert "bounds" in labels


def test_psf_base_describe() -> None:
    """Base _describe uses type(self).__name__ and includes bounds/kernel_bbox.

    GaussianPointSpreadFunction overrides _describe, so a minimal concrete
    subclass is used to exercise the actual base implementation.
    """

    class _MinimalPSF(PointSpreadFunction):
        """Minimal concrete subclass that exercises the base _describe path."""

        @property
        def bounds(self) -> Box:
            return Box.factory[-5:5, -5:5]

        @property
        def kernel_bbox(self) -> Box:
            return Box.factory[-2:3, -2:3]

        def compute_kernel_image(self, *, x: float, y: float) -> Image:
            arr = np.zeros((5, 5))
            arr[2, 2] = 1.0
            return Image(arr, bbox=self.kernel_bbox)

        def compute_stellar_image(self, *, x: float, y: float) -> Image:
            return self.compute_kernel_image(x=x, y=y)

        def compute_stellar_bbox(self, *, x: float, y: float) -> Box:
            return self.kernel_bbox

    psf = _MinimalPSF()
    report = psf._describe()
    assert report.type_name == "_MinimalPSF"
    labels = {f.label for f in report.fields}
    assert "bounds" in labels
    assert "kernel_bbox" in labels


def test_gaussian() -> None:
    """Test the built-in Gaussian PSF implementation."""
    bounds = Box.factory[-1024:1024, -2048:2048]
    psf = GaussianPointSpreadFunction(2.5, bounds=bounds, stamp_size=33)
    assert psf.bounds == bounds

    kernel = psf.compute_kernel_image(x=5.0, y=3.0)
    assert kernel.bbox == psf.kernel_bbox
    assert abs(float(kernel.array.sum()) - 1.0) < 1e-6
    center = kernel.array.shape[0] // 2
    assert np.unravel_index(np.argmax(kernel.array), kernel.array.shape) == (center, center)

    stellar = psf.compute_stellar_image(x=5.25, y=3.75)
    assert stellar.bbox == psf.compute_stellar_bbox(x=5.25, y=3.75)
    assert abs(float(stellar.array.sum()) - 1.0) < 1e-6
    assert stellar.array[center - 1, center] > stellar.array[center + 1, center]
    assert stellar.array[center, center] > stellar.array[center, center - 1]
    assert stellar.array[center, center] > stellar.array[center - 1, center]

    with RoundtripFits(psf) as roundtrip:
        assert roundtrip.result == psf, f"{roundtrip.result} != {psf}"

    with pytest.raises(ValueError, match="stamp_size must be odd"):
        # Even stamp size.
        GaussianPointSpreadFunction(2.5, bounds=bounds, stamp_size=32)

    with pytest.raises(ValueError, match="stamp_size must be positive"):
        # Negative stamp size.
        GaussianPointSpreadFunction(2.5, bounds=bounds, stamp_size=-33)

    with pytest.raises(ValueError, match="sigma must be positive"):
        # Negative sigma.
        GaussianPointSpreadFunction(-2.5, bounds=bounds, stamp_size=33)


def test_piff_writer_normalizes_tuple_metadata():  # intentionally untyped
    """Test that Piff metadata is normalized to JSON-like values."""
    writer = _ArchivePiffWriter()
    writer.write_struct(
        "interp",
        {
            "keys": ("u", "v"),
            "scale": np.float64(1.5),
            "flags": [np.bool_(True), np.int64(3)],
        },
    )
    model = writer.serialize(None)  # type: ignore[arg-type]
    assert model.structs["interp"]["keys"] == ["u", "v"]
    assert model.structs["interp"]["scale"] == 1.5
    assert model.structs["interp"]["flags"] == [True, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.model_dump_json()


def test_piff_writer_rejects_bandpass() -> None:
    """Test that a Piff PSF with a bandpass is rejected on write."""
    galsim = pytest.importorskip("galsim")
    writer = _ArchivePiffWriter()
    bandpass = galsim.Bandpass("wave/1000", wave_type="nm", blue_limit=400.0, red_limit=800.0)
    with pytest.raises(NotImplementedError, match="bandpass"):
        writer.write_bandpass("bandpass", bandpass)


def test_piff_reader_reports_no_bandpass() -> None:
    """Test that we can read serialized Piff PSFs with a Piff library
    that expects a bandpass.
    """
    reader = _ArchivePiffReader(PiffObjectModel(), None)  # type: ignore[arg-type]
    assert reader.read_bandpass("bandpass") is None


@pytest.mark.parametrize("x", [1000.0, 1000.2, 1000.4999, 1000.5, 1000.7])
@pytest.mark.parametrize("y", [2000.0, 2000.5])
def test_piff_stellar_image_centering(x: float, y: float) -> None:
    """Test that Piff stellar images are centered on the requested position,
    including at half-integer positions (DM-57340).
    """
    galsim = pytest.importorskip("galsim")
    piff = pytest.importorskip("piff")
    interp = piff.Mean()
    interp.mean = np.array([1.5, 0.0, 0.0])  # Gaussian sigma, g1, g2
    impl = piff.SimplePSF(piff.Gaussian(), interp)
    impl.wcs = {0: galsim.PixelScale(1.0)}
    impl.pointing = None
    impl.stars = []
    psf = PiffWrapper(impl, bounds=Box.factory[0:4000, 0:4000], stamp_size=25)
    stellar = psf.compute_stellar_image(x=x, y=y)
    assert stellar.bbox == psf.compute_stellar_bbox(x=x, y=y)
    total = stellar.array.sum()
    x_centroid = np.sum(stellar.array.sum(axis=0) * stellar.bbox.x.arange) / total
    y_centroid = np.sum(stellar.array.sum(axis=1) * stellar.bbox.y.arange) / total
    assert x_centroid == pytest.approx(x, abs=1e-4)
    assert y_centroid == pytest.approx(y, abs=1e-4)


@pytest.fixture
def piff_psf() -> PiffWrapper:
    """Return the Piff PSF of the committed schema fixture, which was derived
    from a real PSF model.
    """
    pytest.importorskip("piff")
    psf = read_archive(current_fixture_path(FIXTURE_DIR, "piff_psf"))
    assert isinstance(psf, PiffWrapper)
    return psf


def test_piff(piff_psf: PiffWrapper) -> None:
    """Test round-tripping a Piff PSF through FITS and JSON archives."""
    from piff import PSF

    assert isinstance(piff_psf.piff_psf, PSF)
    with RoundtripFits(piff_psf) as roundtrip1:
        pass
    assert isinstance(roundtrip1.result, PiffWrapper)
    assert roundtrip1.result.bounds == piff_psf.bounds
    assert assert_psfs_equal(roundtrip1.result, piff_psf) > 0
    with RoundtripJson(piff_psf) as roundtrip2:
        pass
    assert isinstance(roundtrip2.result, PiffWrapper)
    assert roundtrip2.result.bounds == piff_psf.bounds
    assert assert_psfs_equal(roundtrip2.result, piff_psf) > 0


@skip_no_h5py
def test_piff_ndf_roundtrip(piff_psf: PiffWrapper) -> None:
    """Test round-tripping a Piff PSF through an NDF archive."""
    with RoundtripNdf(piff_psf) as roundtrip:
        pass
    assert isinstance(roundtrip.result, PiffWrapper)
    assert roundtrip.result.bounds == piff_psf.bounds
    assert assert_psfs_equal(roundtrip.result, piff_psf) > 0
