.. py:currentmodule:: tadpl

.. _tadpl:

#####
tadpl
#####

Image building blocks and tree-based serialization for astronomical data.

``tadpl`` (Tree-based Astronomical Data Persistence Library) is the home of Python data structures for astronomical images and the objects usually attached to them, and of a framework for storing them.
The in-memory types include `images <Image>`, `masks <Mask>`, `masked images <MaskedImage>` and `color images <ColorImage>`, the `boxes <Box>` and other `bounds <Bounds>` that locate them in a larger pixel grid, `sky projections <SkyProjection>` and other `coordinate transforms <Transform>`, :ref:`point-spread function models <reference-psf-models>`, and :ref:`fields <reference-fields>` such as background models.

The library is heavily inspired by the `lsst.afw` package that has been used in previous Rubin Data Previews (and is still used almost exclusively in the Rubin pipelines), but it has been written from scratch with a focus on more intuitive interfaces, better interoperability with the rest of the Python ecosystem (especially `Astropy <https://www.astropy.org/>`__), and generally applying the lessons learned from more than a decade of working with the original `lsst.afw` image types.
It can be used without `lsst.afw`, and every package it requires is available from PyPI, so it can be installed on its own:

.. code:: sh

   pip install tadpl

In addition to in-memory Python types, the library contains a `serialization` framework for storing them via a combination of `FITS <fits>` and `JSON <json>` (with experimental support for `HDF5/NDF <ndf>`).
`Pydantic <https://pydantic.dev/docs/validation/latest/get-started/>`__ is used to represent serializable objects as a tree of simple types (mappable directly to JSON or YAML), while providing hooks for writing image-like arrays and tables in file-format-specific ways.
This approach should be extensible to any file format that can handle JSON-like data and arrays.
While we do not yet have an `ASDF <https://www.asdf-format.org/en/latest/>`__ serialization backend, we have adopted the ASDF schemas for describing times, units, tables, and array references, and hope to explore an ASDF implementation in the future.

See `DMTN-339 <https://dmtn-339.lsst.io>`__ for a more complete description of the rationale for this overhaul of LSST's image types and file formats.

Relationship to lsst.images
---------------------------

The image data products of the Vera C. Rubin Observatory (visit images, difference images, coadds) are defined by the `lsst.images <https://images.lsst.io>`__ package, which builds them from the types defined here and stores them with the same serialization framework.
A file written by ``lsst.images`` can be read with `serialization.read_archive` whenever ``lsst.images`` is installed.

The classes defined here have methods such as ``to_legacy`` and ``from_legacy`` that convert to and from `lsst.afw` types.
Those methods import `lsst.afw` when they are called, so they can only be used where the LSST Science Pipelines are installed.
The `guide for afw users <https://images.lsst.io/user-guide/for-afw-users.html>`__ in the ``lsst.images`` documentation describes how the types of the two libraries correspond.

Stability
---------

``tadpl`` is still under heavy development, and we are not yet ready to declare the full Python API to be stable.
The commitments that ``lsst.images`` makes for the Python objects that correspond to released Rubin data products cover the parts of those objects that are defined here.
Everything else, including the serialization system, is still subject to change without notice.

User Guides
-----------

Conceptual and how-to guides for working with the ``tadpl`` Python library.

.. toctree::
   :maxdepth: 2

   user-guide/index.rst

API Reference
-------------

Detailed information about Python interfaces, organized by subpackage.

.. toctree::
   :maxdepth: 2

   reference/index.rst

Schemas
-------

Documentation for how concrete ``tadpl`` types are stored.
All concrete `serialization` implementations use the same schemas, but map them to different on-disk representations.

.. toctree::
   :maxdepth: 1

   schema-versioning.rst
   schemas/index.rst

Changes
-------

.. toctree::
   :maxdepth: 1

   CHANGES.rst

For Developers
--------------

.. toctree::
   :maxdepth: 1

   extending.rst
   admin-cli.rst
   model-diagrams.rst
