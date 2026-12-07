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

from tadpl.fits import FitsCompressionOptions


def test_fits_compression_from_recipe() -> None:
    """Test that we can convert butler configuration for a compression
    write recipe into a FitsCompressionOptions dict.
    """
    config = {
        "image": {
            "algorithm": "RICE_1",
            "quantization": {
                "dither": "SUBTRACTIVE_DITHER_2",
                "scaling": "STDEV_MASKED",
                "mask_planes": ["NO_DATA", "INTRP"],
                "level": 16.0,
            },
        },
        "mask": {
            "algorithm": "GZIP_2",
        },
    }
    assert FitsCompressionOptions.model_validate(config["image"]) == FitsCompressionOptions.LOSSY
    assert FitsCompressionOptions.model_validate(config["mask"]) == FitsCompressionOptions.DEFAULT
