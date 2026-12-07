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
    "Field",
    "FieldSerializationModel",
)

from typing import Annotated

import pydantic

from ._chebyshev import ChebyshevField, ChebyshevFieldSerializationModel
from ._product import ProductField, ProductFieldSerializationModel
from ._spline import SplineField, SplineFieldSerializationModel
from ._sum import SumField, SumFieldSerializationModel

# Since Sphinx can't handle doc links to type aliases, whenever we annotate
# a type as `Field`, we override the docs to say `BaseField`, since
# `BaseField` is a base class that serves as a much more useful doc link, and
# because the hierarchy is closed they're equivalent.  But we have to use
# `Field` in the type annotations because there's no way to declare to MyPy
# et all that the hierarchy is closed.

type Field = ChebyshevField | ProductField | SplineField | SumField
type FieldSerializationModel = Annotated[
    ChebyshevFieldSerializationModel
    | ProductFieldSerializationModel
    | SplineFieldSerializationModel
    | SumFieldSerializationModel,
    pydantic.Field(discriminator="field_type"),
]


ProductFieldSerializationModel.model_rebuild()
SumFieldSerializationModel.model_rebuild()
