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

import importlib
import importlib.metadata
import sys
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import pytest

from tadpl import MaskedImage, SkyProjection
from tadpl._image import ImageSerializationModel
from tadpl._masked_image import MaskedImageSerializationModel
from tadpl.serialization import ArchiveReadError, ArchiveTree, class_for_schema, public_type_for_schema
from tadpl.serialization._io import _BUILTIN_SCHEMA_PROVIDERS, _REGISTRY, register_schema_class


def test_unknown_returns_none() -> None:
    """Verify class_for_schema returns None for an unrecognised schema name."""
    assert class_for_schema("does-not-exist") is None


def test_masked_image_registered() -> None:
    """Verify masked_image is registered and maps to
    MaskedImageSerializationModel.
    """
    cls = class_for_schema("masked_image")
    assert cls is MaskedImageSerializationModel


def test_nested_image_registered() -> None:
    """Verify nested types like image are registered so sub-models can
    be read directly.
    """
    # Nested types are registered too -- "register all" was the spec
    # decision so callers can read sub-models directly.
    cls = class_for_schema("image")
    assert cls is ImageSerializationModel


def test_duplicate_registration_raises() -> None:
    """Verify re-registering a class is a no-op but a conflicting class
    raises RuntimeError.
    """
    # Re-registering the same class is a no-op.
    register_schema_class(MaskedImageSerializationModel)

    # Defining a subclass that redeclares SCHEMA_NAME triggers
    # __pydantic_init_subclass__, which calls register_schema_class
    # with a different class object under an existing name.  That
    # call raises RuntimeError.
    with pytest.raises(RuntimeError):

        class _Imposter(MaskedImageSerializationModel):  # type: ignore[misc]
            SCHEMA_NAME: ClassVar[str] = "masked_image"
            SCHEMA_VERSION: ClassVar[str] = "1.0.0"


def test_reexecuted_module_registers_its_class_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a module that is executed again, as it is when it has been
    dropped from `sys.modules` and is imported a second time, replaces the
    class it registered.
    """
    module_name = "_reexecuted_schema_test_module"
    schema_name = "_reexecuted_schema_test"
    (tmp_path / f"{module_name}.py").write_text(
        "from typing import Any, ClassVar\n"
        "\n"
        "from tadpl.serialization import ArchiveTree\n"
        "\n"
        "\n"
        "class Tree(ArchiveTree):\n"
        f"    SCHEMA_NAME: ClassVar[str] = {schema_name!r}\n"
        "    SCHEMA_VERSION: ClassVar[str] = '1.0.0'\n"
        "    MIN_READ_VERSION: ClassVar[int] = 1\n"
        "\n"
        "    def deserialize(self, archive: Any, **kwargs: Any) -> Any:\n"
        "        raise AssertionError('not used')\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    try:
        first = importlib.import_module(module_name).Tree
        assert class_for_schema(schema_name) is first
        del sys.modules[module_name]
        second = importlib.import_module(module_name).Tree
        assert second is not first
        assert class_for_schema(schema_name) is second
    finally:
        sys.modules.pop(module_name, None)
        _REGISTRY.pop(schema_name, None)


def test_builtin_provider_loaded_on_miss() -> None:
    """Verify builtin schema providers are loaded lazily on a registry
    cache miss.
    """
    schema_names = ("gaussian_psf", "image_basis_convolution_kernel", "piff_psf")
    saved = {schema_name: _REGISTRY.pop(schema_name, None) for schema_name in schema_names}
    try:
        for schema_name in schema_names:
            cls = class_for_schema(schema_name)
            assert cls is not None, f"schema_name={schema_name!r}: expected a registered class"
            assert cls.SCHEMA_NAME == schema_name, f"schema_name={schema_name!r}: SCHEMA_NAME mismatch"
    finally:
        # Preserve any registrations that existed before this test, even
        # if an assertion above fails.
        _REGISTRY.update({schema_name: cls for schema_name, cls in saved.items() if cls is not None})


def test_builtin_providers_are_named_by_public_modules() -> None:
    """Verify each builtin provider names its class by a module that is
    part of the public interface.
    """
    for schema_name, provider in _BUILTIN_SCHEMA_PROVIDERS.items():
        module_name, _, _ = provider.partition(":")
        assert not any(part.startswith("_") for part in module_name.split(".")), (
            f"schema_name={schema_name!r}: {provider!r} names a private module"
        )


def _patch_schema_entry_points(group: str, *entry_points: Any) -> Any:
    """Patch entry point discovery so that only ``group`` has entry points."""

    def entry_points_for(**kwargs: Any) -> list[Any]:
        if kwargs["group"] != group:
            return []
        return [entry_point for entry_point in entry_points if kwargs.get("name") in (None, entry_point.name)]

    return mock.patch.object(importlib.metadata, "entry_points", side_effect=entry_points_for)


@pytest.mark.parametrize("group", ["tadpl.schemas", "lsst.images.schemas"])
def test_entry_point_provider_loaded_on_miss(group: str) -> None:
    """Verify entry-point providers are loaded lazily on a registry
    cache miss, from the group this package defines and from the one
    ``lsst.images`` defined for the same purpose.
    """

    class _EntryPointTree(ArchiveTree):
        SCHEMA_NAME: ClassVar[str] = "_entry_point_schema_test"
        SCHEMA_VERSION: ClassVar[str] = "1.0.0"
        MIN_READ_VERSION: ClassVar[int] = 1

        def deserialize(self, archive: Any, **kwargs: Any) -> MaskedImage:
            raise AssertionError("not used")

    class _FakeEntryPoint:
        name = "_entry_point_schema_test"
        value = "tests.test_serialization_registry:_EntryPointTree"

        def load(self) -> type[ArchiveTree]:
            return _EntryPointTree

    _REGISTRY.pop("_entry_point_schema_test", None)
    try:
        with _patch_schema_entry_points(group, _FakeEntryPoint()) as entry_points:
            cls = class_for_schema("_entry_point_schema_test")
        # The second group is only read when the first has no provider.
        groups_read = ["tadpl.schemas", "lsst.images.schemas"]
        assert entry_points.call_args_list == [
            mock.call(group=group_read, name="_entry_point_schema_test")
            for group_read in groups_read[: groups_read.index(group) + 1]
        ]
        assert cls is _EntryPointTree
    finally:
        _REGISTRY.pop("_entry_point_schema_test", None)


def test_entry_point_provider_in_both_groups_is_loaded_once() -> None:
    """Verify a provider that declares its schema in both entry point
    groups is loaded once.
    """

    class _BothGroupsTree(ArchiveTree):
        SCHEMA_NAME: ClassVar[str] = "_both_groups_schema_test"
        SCHEMA_VERSION: ClassVar[str] = "1.0.0"
        MIN_READ_VERSION: ClassVar[int] = 1

        def deserialize(self, archive: Any, **kwargs: Any) -> MaskedImage:
            raise AssertionError("not used")

    loads: list[str] = []

    class _FakeEntryPoint:
        name = "_both_groups_schema_test"
        value = "tests.test_serialization_registry:_BothGroupsTree"

        def __init__(self, group: str) -> None:
            self.group = group

        def load(self) -> type[ArchiveTree]:
            loads.append(self.group)
            return _BothGroupsTree

    def entry_points_for(**kwargs: Any) -> list[Any]:
        return [_FakeEntryPoint(kwargs["group"])]

    _REGISTRY.pop("_both_groups_schema_test", None)
    try:
        with mock.patch.object(importlib.metadata, "entry_points", side_effect=entry_points_for):
            cls = class_for_schema("_both_groups_schema_test")
        assert cls is _BothGroupsTree
        assert loads == ["tadpl.schemas"]
    finally:
        _REGISTRY.pop("_both_groups_schema_test", None)


class _NotATree:
    """Stands in for a schema class that derives from the ``ArchiveTree`` of
    another package.
    """


class _NotATreeEntryPoint:
    name = "_not_a_tree_schema_test"
    value = "tests.test_serialization_registry:_NotATree"

    def load(self) -> type:
        return _NotATree


def test_entry_point_that_registers_nothing_is_an_error() -> None:
    """Verify a ``tadpl.schemas`` provider has to register its schema."""
    with _patch_schema_entry_points("tadpl.schemas", _NotATreeEntryPoint()):
        with pytest.raises(ArchiveReadError, match="did not register that schema"):
            class_for_schema("_not_a_tree_schema_test")


def test_lsst_images_entry_point_that_registers_nothing_is_ignored() -> None:
    """Verify an ``lsst.images.schemas`` provider that supplies no class
    for this package, as one of a version of ``lsst.images`` that does not
    use this package does not, is treated as no provider at all.
    """
    with _patch_schema_entry_points("lsst.images.schemas", _NotATreeEntryPoint()):
        assert class_for_schema("_not_a_tree_schema_test") is None


def test_concrete_type() -> None:
    """Verify public_type_for_schema returns MaskedImage for the
    masked_image schema.
    """
    assert public_type_for_schema("masked_image") is MaskedImage


def test_generic_in_memory_type() -> None:
    """Verify public_type_for_schema returns SkyProjection for the
    sky_projection schema.
    """
    # ProjectionSerializationModel produces a Projection (its PUBLIC_TYPE
    # is the unparameterised class, not Projection[Any]).
    assert public_type_for_schema("sky_projection") is SkyProjection


def test_unregistered_schema_returns_none() -> None:
    """Verify public_type_for_schema returns None for an unregistered
    schema name.
    """
    assert public_type_for_schema("no-such-schema") is None


def _all_concrete_archive_tree_subclasses() -> list[type]:
    """Return all concrete ArchiveTree subclasses that declare SCHEMA_NAME."""
    seen: list[type] = []
    stack: list[type] = list(ArchiveTree.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if "SCHEMA_NAME" in cls.__dict__:
            seen.append(cls)
    return seen


def test_every_subclass_registered() -> None:
    """Verify every package-local ArchiveTree subclass with SCHEMA_NAME
    is registered.
    """
    # Test-local classes from other test methods may linger in
    # __subclasses__ after their cleanup runs; restrict the check to
    # classes whose modules belong to the package itself.
    missing: list[str] = []
    for cls in _all_concrete_archive_tree_subclasses():
        if not cls.__module__.startswith("tadpl"):
            continue
        registered = _REGISTRY.get(cls.SCHEMA_NAME)
        if registered is None or registered is not cls:
            missing.append(f"{cls.__qualname__} -> {cls.SCHEMA_NAME}")
    assert missing == [], f"Unregistered subclasses: {missing}"


def test_every_registered_class_declares_public_type() -> None:
    """Verify every package-local registered ArchiveTree class declares
    PUBLIC_TYPE.
    """
    # Restrict to package-local classes; test-only ArchiveTree
    # subclasses (e.g. tests/test_schema_versioning.py's
    # _DummyArchiveTree) may register but are not part of the package.
    unresolved: list[str] = []
    for cls in _REGISTRY.values():
        if not cls.__module__.startswith("tadpl"):
            continue
        if not isinstance(getattr(cls, "PUBLIC_TYPE", None), type):
            unresolved.append(cls.__qualname__)
    assert unresolved == [], f"No PUBLIC_TYPE declared: {unresolved}"
