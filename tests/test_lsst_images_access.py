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

"""Tests that the names ``lsst.images`` uses from outside the public
interface of this package exist.

``lsst.images`` adds conversions to and from the types of the LSST Science
Pipelines to the classes defined here, and derives its own data models from
them.  Both read state and call hooks that are not public.  A name listed
here cannot be renamed or removed without making the same change in
``lsst.images``.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

import pytest

from tadpl import BackgroundMap, DescribableMixin, GeneralizedImage, MaskedImageSerializationModel
from tadpl.fields import BaseField
from tadpl.serialization import read_archive
from tadpl.tests import current_fixture_path

FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"

MODULE_NAMES = {
    "tadpl._concrete_bounds": ["BoundsSerializationModel"],
    "tadpl._transforms._ast": ["FrameDict", "FrameSet", "PolyMap"],
    "tadpl._transforms._frames": ["DetectorFrame", "FieldAngleFrame", "FocalPlaneFrame", "Frame"],
    "tadpl.tests._minify_for_fixtures": ["minify"],
}

# Hooks that the classes of ``lsst.images`` call or override.
CLASS_HOOKS: dict[type, list[str]] = {
    BackgroundMap: ["_render_adjustment"],
    BaseField: ["_handle_factor_units", "_multiply_constant"],
    DescribableMixin: ["_describe"],
    GeneralizedImage: ["_finish_deserialize", "_handle_getitem_args", "_transfer_metadata"],
    MaskedImageSerializationModel: ["_deserialize_planes"],
}

# State of an object of each kind, by the name of the schema it is saved
# with.
INSTANCE_STATE = {
    "background_map": ["_subtracted"],
    "chebyshev_field": ["_coefficients"],
    "gaussian_psf": ["_stamp_size"],
    "image": ["_array", "_bbox", "_metadata", "_opaque_metadata"],
    "image_basis_convolution_kernel": ["_kernel_bbox"],
    "mask": ["_metadata", "_opaque_metadata"],
    "masked_image": ["_mask", "_metadata", "_opaque_metadata", "_variance"],
    "piff_psf": ["_impl", "_stamp_size"],
    "product_field": ["_operands"],
    "sky_projection": ["_pixel_to_sky"],
    "transform": ["_ast_mapping"],
}


@pytest.mark.parametrize("module_name", sorted(MODULE_NAMES))
def test_private_module_names(module_name: str) -> None:
    """The private modules that ``lsst.images`` imports define the names it
    takes from them.
    """
    module = importlib.import_module(module_name)
    missing = [name for name in MODULE_NAMES[module_name] if not hasattr(module, name)]
    assert missing == []


@pytest.mark.parametrize("cls", sorted(CLASS_HOOKS, key=lambda cls: cls.__name__))
def test_class_hooks(cls: type) -> None:
    """Each class defines the hooks that ``lsst.images`` calls or overrides."""
    missing = [name for name in CLASS_HOOKS[cls] if not callable(inspect.getattr_static(cls, name, None))]
    assert missing == []


@pytest.mark.parametrize("schema_name", sorted(INSTANCE_STATE))
def test_instance_state(schema_name: str) -> None:
    """An object of each kind has the state that ``lsst.images`` reads."""
    if schema_name == "piff_psf":
        pytest.importorskip("piff")
    instance: Any = read_archive(current_fixture_path(FIXTURE_DIR, schema_name))
    missing = [name for name in INSTANCE_STATE[schema_name] if not hasattr(instance, name)]
    assert missing == []
