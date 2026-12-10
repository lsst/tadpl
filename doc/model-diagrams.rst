.. py:currentmodule:: tadpl

.. _tadpl-model-diagrams:

###############
Model diagrams
###############

The `tadpl-admin diagram <admin-cli.html#tadpl-admin-diagram>`__ subcommand renders the composition layout of a ``tadpl`` serialization model: which model nests which sub-models, where unions branch, and which fields are lists or mappings.
It is useful for documentation, for presentations, and for understanding an unfamiliar data product.

The diagram describes the Python/Pydantic composition of a model, not the on-disk byte layout of any particular container.

Quick start
===========

Pass a schema name to diagram the abstract model.
Three output formats are available via ``--format`` (default ``mermaid``): ``mermaid`` and ``dot`` are graph descriptions for `Mermaid <https://mermaid.js.org>`_ and `Graphviz <https://graphviz.org>`_, and ``tree`` is an indented hierarchy in the style of the ``tree`` command.

.. code-block:: bash

   tadpl-admin diagram masked-image                      # Mermaid (default)
   tadpl-admin diagram sky-projection --format dot | dot -Tsvg -o projection.svg
   tadpl-admin diagram image --format tree

Output is plain text written to standard output (or to ``--output PATH``); the subcommand never invokes a renderer itself.
List the schema names that can be diagrammed with ``--list``.
The schemas that other installed packages provide, such as the ``visit_image`` schema of ``lsst.images``, are diagrammed in the same way.

By default only model composition is shown; scalar fields (including schema bookkeeping such as ``schema_version``) are omitted, and an all-scalar model collapses to a bare leaf.
Pass ``--attributes`` to list the scalar fields as well.

Nodes are labelled with the public class name people interact with (``Image``, ``SkyProjection``, ...) rather than the underlying serialization model; the serialization helpers that have no public class keep their own names.
Pass ``--serialization-names`` to label everything with the raw serialization-model class names instead.

The ``tree`` format is the most convenient for a terminal or a documentation code block.
The two ``--collapse`` options in this example keep the butler provenance and the coordinate transforms as leaves, which would otherwise be expanded in full:

.. code-block:: bash

   tadpl-admin diagram image --format tree --collapse ButlerInfo --collapse Transform

.. code-block:: text

   Image
   ├── butler_info?: ButlerInfo
   ├── data (one of):
   │   ├── ArrayReferenceQuantityModel
   │   ├── ArrayReferenceModel
   │   ├── InlineArrayModel
   │   └── InlineArrayQuantityModel
   └── sky_projection?: SkyProjection
       ├── butler_info?: ButlerInfo
       ├── pixel_to_sky: Transform
       └── fits_approximation?: Transform

Field-name markers record cardinality: ``?`` marks an optional field, ``*`` a list, and ``+`` a mapping.
A union field is shown as ``(one of)`` with one branch per member type, and ``…(other)`` marks a union that also admits non-model types (for example a raw ``Any``).
A field that points back to a model already on the current branch is marked ``(↻)`` rather than expanded again, so recursive models terminate.

Controlling detail
==================

Serialization-plumbing helpers that carry array or table payloads (``ArrayReferenceModel``, ``InlineArrayModel``, ``TableModel`` and similar) are collapsed to leaves by default, because their internals are uninteresting for a layout view.
There are many options to control whether fields or types are hidden or shown and whether a type should be collapsed.
The `full set of options are described on the CLI page <admin-cli.html#tadpl-admin-diagram>`__.

``--collapse`` and ``--expand`` match by name (the unparameterized class name), matching either the public or the serialization name, so ``--collapse Image`` and ``--collapse ImageSerializationModel`` are equivalent; ``--hide-field`` matches the field name.

Diagramming a concrete file
===========================

With ``--from-file PATH`` the diagram is built from a serialized file rather than from a model's type annotations.
Only the on-disk reference tree is read (pointers, not pixel data), so this is cheap even for large images.

Because it follows the actual stored values, a file diagram collapses each union to the member that is really present.
The abstract diagram of ``Image`` above shows four ways its ``data`` can be stored; for a masked image saved as JSON, which holds its arrays inline, the diagram resolves to:

.. code-block:: bash

   tadpl-admin diagram --from-file masked_image.json --format tree

.. code-block:: text

   MaskedImage
   ├── image: Image
   │   └── data: InlineArrayModel
   ├── mask: Mask
   │   └── data*: InlineArrayModel
   └── variance: Image
       └── data: InlineArrayModel

A file diagram reports only what the file holds: a model whose list or dict field is empty shows no edge for it, even if the model could in principle contain sub-models there.

``MODEL`` and ``--from-file`` are mutually exclusive; provide exactly one.

Here is the same file as a Mermaid diagram, from the command:

.. code-block:: bash

   tadpl-admin diagram --from-file masked_image.json --format mermaid

.. mermaid::

   classDiagram
  class MaskedImage["MaskedImage"] {
  }
  class Image["Image"] {
  }
  class InlineArrayModel["InlineArrayModel"] {
  }
  class Mask["Mask"] {
  }
  MaskedImage --> Image : image
  MaskedImage --> Mask : mask
  MaskedImage --> Image : variance
  Image --> InlineArrayModel : data
  Mask --> InlineArrayModel : data*

The documentation of ``lsst.images`` shows the diagram of a Rubin visit image made this way.

Programmatic use
================

The subcommand is a thin wrapper around `tadpl.diagram`, which the documentation build and other tooling can call directly.
`~tadpl.diagram.build_graph` walks a model class, `~tadpl.diagram.graph_from_file` walks a file, and `~tadpl.diagram.render` serializes the resulting graph to one of the three formats.
`~tadpl.diagram.make_policy` builds the policy; the library defaults to the full, literal view (serialization names, scalar fields included), so pass options such as ``make_policy(public_names=True, include_attributes=False)`` for the curated view the subcommand shows by default.

.. code-block:: python

   from tadpl import MaskedImageSerializationModel
   from tadpl.serialization._asdf_utils import ArrayReferenceModel
   from tadpl.diagram import build_graph, render

   graph = build_graph(MaskedImageSerializationModel[ArrayReferenceModel])
   print(render(graph, "mermaid"))
