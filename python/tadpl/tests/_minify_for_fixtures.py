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

"""Minify a real on-disk archive into a small test fixture.

Reads a file via the appropriate input archive, takes a small subset of the
in-memory object, and writes the result.  Used to populate fixture variants
under ``tests/data/schemas/`` with derived-from-real test data that exercises
the full read path.

How to subset an object depends entirely on its type, so this module holds
only the driver.  The package that owns a type provides its minifier through
an entry point in the ``tadpl.minifiers`` group, named after the schema it
handles::

    [project.entry-points."tadpl.minifiers"]
    my_image = "my_package.fixtures:minify_my_image"

A minifier is a callable that takes the object read from the archive and
returns a small object of the same type.  A good one keeps the real
single-instance structures that synthetic fixtures cannot reproduce, trims
homogeneous repeated collections to a representative few, and crops pixel
data to a handful of pixels.

A fixture written this way must then be put in canonical form with
``tadpl-admin fixtures refresh``.

The helper is invoked manually by developers when they have a real on-disk
file to derive from.
"""

from __future__ import annotations

__all__ = ("minify",)

import importlib.metadata
import os
from collections.abc import Callable
from typing import Any

from ..serialization import open_archive

_MINIFIER_ENTRY_POINT_GROUP = "tadpl.minifiers"
"""Entry point group for the functions that subset one type of object."""


def minify(in_path: str, out_path: str) -> None:
    """Read a real archive at ``in_path``, take a small subset, and write it.

    Parameters
    ----------
    in_path
        Path to a FITS (``.fits`` / ``.fits.gz``) or NDF (``.sdf`` / ``.ndf``)
        file to read.
    out_path
        Path to the output file to write. The parent directory is
        created if it does not exist. Can be any supported file format.
        File extension controls the output format.

    Raises
    ------
    ValueError
        If the file extension is not recognised.
    NotImplementedError
        If no minifier is registered for the schema of the file.
    RuntimeError
        If more than one minifier is registered for the schema of the file.
    """
    with open_archive(in_path) as reader:
        schema_name = reader.info.schema_name
        minifier = _load_minifier(schema_name)
        obj = reader.read()
    subset = minifier(obj)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subset.write(out_path)


def _load_minifier(schema_name: str) -> Callable[[Any], Any]:
    """Return the minifier registered for the schema with the given name."""
    entry_points = list(importlib.metadata.entry_points(group=_MINIFIER_ENTRY_POINT_GROUP, name=schema_name))
    match entry_points:
        case []:
            raise NotImplementedError(f"No minifier is registered for schema {schema_name!r}.")
        case [entry_point]:
            return entry_point.load()
        case _:
            providers = ", ".join(entry_point.value for entry_point in entry_points)
            raise RuntimeError(
                f"More than one minifier is registered for schema {schema_name!r}: {providers}."
            )
