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

"""Tests for the coercion of read parameters by the butler formatter."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
from unittest import mock

import pytest

from tadpl import Box
from tadpl.formatters import GenericFormatter, _load_parameter_coercers


class _ForeignBox(NamedTuple):
    """A bounding box type that this package knows nothing about."""

    y0: int
    y1: int
    x0: int
    x1: int


def _coerce_foreign_box(value: Any) -> Any:
    """Convert a `_ForeignBox` to a `Box`, declining anything else."""
    if isinstance(value, _ForeignBox):
        return Box.factory[value.y0 : value.y1, value.x0 : value.x1]
    return NotImplemented


def _decline(value: Any) -> Any:
    """Decline to convert any value."""
    return NotImplemented


def _return_string(value: Any) -> Any:
    """Convert any value to something that is not a `Box`."""
    return "not a box"


class _FakeEntryPoint:
    """Stand-in for an entry point in the ``tadpl.parameter_coercers``
    group.
    """

    def __init__(self, coercer: Callable[[Any], Any]) -> None:
        self._coercer = coercer

    def load(self) -> Callable[[Any], Any]:
        return self._coercer


@pytest.fixture(autouse=True)
def _forget_loaded_coercers() -> Iterator[None]:
    """Stop coercers loaded for one test from being seen by another."""
    _load_parameter_coercers.cache_clear()
    yield
    _load_parameter_coercers.cache_clear()


def _patch_entry_points(*coercers: Callable[[Any], Any]) -> Any:
    """Return a patch that registers the given coercers, in order."""
    return mock.patch(
        "importlib.metadata.entry_points",
        return_value=[_FakeEntryPoint(coercer) for coercer in coercers],
    )


def test_box_is_passed_through_without_looking_for_coercers() -> None:
    """Verify a bbox that is already a Box is left alone."""
    box = Box.factory[1:4, 2:6]
    parameters: dict[str, Any] = {"bbox": box}
    with _patch_entry_points(_coerce_foreign_box) as entry_points:
        result = GenericFormatter._coerce_parameters(parameters)
    assert result["bbox"] is box
    entry_points.assert_not_called()


def test_registered_coercer_converts_bbox() -> None:
    """Verify a registered coercer converts a bbox of a foreign type, in
    place.
    """
    parameters: dict[str, Any] = {"bbox": _ForeignBox(1, 4, 2, 6), "other": 3}
    with _patch_entry_points(_coerce_foreign_box) as entry_points:
        result = GenericFormatter._coerce_parameters(parameters)
    entry_points.assert_called_once_with(group="tadpl.parameter_coercers", name="bbox")
    assert result is parameters
    assert parameters == {"bbox": Box.factory[1:4, 2:6], "other": 3}


def test_coercer_that_declines_is_skipped() -> None:
    """Verify a coercer that returns NotImplemented lets the next one try."""
    parameters: dict[str, Any] = {"bbox": _ForeignBox(1, 4, 2, 6)}
    with _patch_entry_points(_decline, _coerce_foreign_box):
        GenericFormatter._coerce_parameters(parameters)
    assert parameters["bbox"] == Box.factory[1:4, 2:6]


def test_bbox_that_no_coercer_accepts_raises() -> None:
    """Verify a bbox of a type nothing can convert is reported by parameter
    name and type.
    """
    with _patch_entry_points(_decline):
        with pytest.raises(TypeError, match="'bbox'.*_ForeignBox"):
            GenericFormatter._coerce_parameters({"bbox": _ForeignBox(1, 4, 2, 6)})
    _load_parameter_coercers.cache_clear()
    with _patch_entry_points():
        with pytest.raises(TypeError, match="'bbox'.*_ForeignBox"):
            GenericFormatter._coerce_parameters({"bbox": _ForeignBox(1, 4, 2, 6)})


def test_coercer_that_returns_the_wrong_type_raises() -> None:
    """Verify a coercer cannot hand back something that is still not a
    Box.
    """
    with _patch_entry_points(_return_string):
        with pytest.raises(TypeError, match="'bbox'.*str"):
            GenericFormatter._coerce_parameters({"bbox": _ForeignBox(1, 4, 2, 6)})


def test_coercers_are_loaded_once() -> None:
    """Verify the entry points are only searched the first time a parameter
    needs converting.
    """
    with _patch_entry_points(_coerce_foreign_box) as entry_points:
        GenericFormatter._coerce_parameters({"bbox": _ForeignBox(1, 4, 2, 6)})
        GenericFormatter._coerce_parameters({"bbox": _ForeignBox(0, 2, 0, 2)})
    entry_points.assert_called_once()


def test_parameters_without_an_expected_type_are_untouched() -> None:
    """Verify parameters this package has no expected type for are not
    converted.
    """
    value = _ForeignBox(1, 4, 2, 6)
    parameters: dict[str, Any] = {"something_else": value}
    with _patch_entry_points(_coerce_foreign_box) as entry_points:
        GenericFormatter._coerce_parameters(parameters)
    assert parameters["something_else"] is value
    entry_points.assert_not_called()
