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

import astropy.units as u
import numpy as np
import pytest

from tadpl import Box, GeneralFrame, Image, MaskedImage, MaskPlane, MaskSchema
from tadpl.serialization import open_archive
from tadpl.tests import TemporaryButler, make_random_sky_projection

try:
    # The formatter module requires lsst.daf.butler.
    from tadpl.formatters import GenericFormatter, _TreeCache

    HAVE_BUTLER = True
except ImportError:
    HAVE_BUTLER = False

skip_no_butler = pytest.mark.skipif(not HAVE_BUTLER, reason="lsst.daf.butler could not be imported.")


def _count_ser_opens():
    """Return a patch that counts calls to tadpl.serialization.open."""
    import unittest.mock

    return unittest.mock.patch("tadpl.serialization.open_archive", side_effect=open_archive)


def _reset_cache() -> None:
    """Reset the GenericFormatter tree cache to an empty state."""
    GenericFormatter._tree_cache.value = _TreeCache()


@pytest.fixture(scope="session")
def masked_image() -> MaskedImage:
    """Return a small MaskedImage that has a sky projection."""
    rng = np.random.default_rng(29)
    image = Image(rng.normal(100.0, 8.0, size=(6, 8)), dtype=np.float64, unit=u.nJy, yx0=(5, 8))
    return MaskedImage(
        image,
        mask_schema=MaskSchema([MaskPlane("BAD", "Pixel is bad.")]),
        sky_projection=make_random_sky_projection(rng, GeneralFrame(unit=u.pix), image.bbox),
    )


@skip_no_butler
def test_free_component_reads_share_one_open(masked_image: MaskedImage) -> None:
    """Verify multiple free component reads share a single
    serialization.open_archive call.
    """
    with TemporaryButler(masked_image="MaskedImageV2") as helper:
        helper.butler.put(masked_image, helper.masked_image)
        _reset_cache()
        with _count_ser_opens() as mocked:
            bbox = helper.butler.get(helper.masked_image.makeComponentRef("bbox"))
            assert mocked.call_count == 1
            unit = helper.butler.get(helper.masked_image.makeComponentRef("unit"))
            sky_projection = helper.butler.get(helper.masked_image.makeComponentRef("sky_projection"))
            assert mocked.call_count == 1
        assert bbox == masked_image.bbox
        assert unit == masked_image.unit
        assert sky_projection == masked_image.sky_projection
    _reset_cache()


@skip_no_butler
def test_cached_components_are_independent(masked_image: MaskedImage) -> None:
    """Verify repeated component reads return equal but independent objects."""
    with TemporaryButler(masked_image="MaskedImageV2") as helper:
        helper.butler.put(masked_image, helper.masked_image)
        _reset_cache()
        ref = helper.masked_image.makeComponentRef("sky_projection")
        first = helper.butler.get(ref)
        second = helper.butler.get(ref)
        assert first == second
        assert first is not second
    _reset_cache()


@skip_no_butler
def test_pixel_component_falls_back_to_file(masked_image: MaskedImage) -> None:
    """Verify pixel component reads bypass the cache and re-open the file."""
    with TemporaryButler(masked_image="MaskedImageV2") as helper:
        helper.butler.put(masked_image, helper.masked_image)
        _reset_cache()
        with _count_ser_opens() as mocked:
            helper.butler.get(helper.masked_image.makeComponentRef("bbox"))
            assert mocked.call_count == 1
            image = helper.butler.get(helper.masked_image.makeComponentRef("image"))
            assert mocked.call_count == 2
        np.testing.assert_array_equal(image.array, masked_image.image.array)
    _reset_cache()


@skip_no_butler
def test_parameterized_read_bypasses_cache(masked_image: MaskedImage) -> None:
    """Verify a parameterized (bbox) component read bypasses the cache."""
    with TemporaryButler(masked_image="MaskedImageV2") as helper:
        helper.butler.put(masked_image, helper.masked_image)
        _reset_cache()
        bbox = masked_image.bbox
        cutout_box = Box.factory[bbox.y.start : bbox.y.start + 2, bbox.x.start : bbox.x.start + 2]
        with _count_ser_opens() as mocked:
            helper.butler.get(helper.masked_image.makeComponentRef("bbox"))
            assert mocked.call_count == 1
            cutout = helper.butler.get(
                helper.masked_image.makeComponentRef("image"), parameters={"bbox": cutout_box}
            )
            assert mocked.call_count == 2
        assert cutout.bbox == cutout_box
    _reset_cache()


@skip_no_butler
def test_full_read_populates_cache(masked_image: MaskedImage) -> None:
    """Verify a full object read populates the cache for subsequent component
    reads.
    """
    with TemporaryButler(masked_image="MaskedImageV2") as helper:
        helper.butler.put(masked_image, helper.masked_image)
        _reset_cache()
        helper.butler.get(helper.masked_image)
        with _count_ser_opens() as mocked:
            helper.butler.get(helper.masked_image.makeComponentRef("unit"))
            assert mocked.call_count == 0
    _reset_cache()


@skip_no_butler
def test_cache_invalidated_across_datasets(masked_image: MaskedImage) -> None:
    """Verify the cache is invalidated when switching between dataset
    references.
    """
    with TemporaryButler(mi_a="MaskedImageV2", mi_b="MaskedImageV2") as helper:
        helper.butler.put(masked_image, helper.mi_a)
        helper.butler.put(masked_image, helper.mi_b)
        _reset_cache()
        with _count_ser_opens() as mocked:
            helper.butler.get(helper.mi_a.makeComponentRef("bbox"))
            assert mocked.call_count == 1
            helper.butler.get(helper.mi_b.makeComponentRef("bbox"))
            assert mocked.call_count == 2
            # mi_b evicted mi_a, so reading mi_a again reopens its file.
            helper.butler.get(helper.mi_a.makeComponentRef("unit"))
            assert mocked.call_count == 3
    _reset_cache()
