.. py:currentmodule:: tadpl

.. _tadpl-extending:

###################################
Extending tadpl from other packages
###################################

A package that defines its own data products on top of ``tadpl`` tells ``tadpl`` about them through `entry points <https://packaging.python.org/en/latest/specifications/entry-points/>`__ declared in its ``pyproject.toml``.
Entry points are read from the metadata of installed packages, so nothing in the other package is imported until it is needed.
There are four entry point groups.

.. note::

   Entry points are part of a package's installed metadata.
   After adding or changing one, reinstall the package (or, for a package set up with EUPS, run ``scons pkginfo``) before expecting ``tadpl`` to see it.

Schemas
=======

The ``tadpl.schemas`` group lets `serialization.read_archive` find the class that reads a file from the name of the schema recorded in it, without the caller importing the package that defines that class first.
The name of the entry point is the ``SCHEMA_NAME`` of the model and its value is the `serialization.ArchiveTree` subclass:

.. code-block:: toml

   [project.entry-points."tadpl.schemas"]
   my_image = "my_package._my_image:MyImageSerializationModel"

See :ref:`tadpl-schema-discovery` for how the lookup works and what else a package that owns schemas should do.

Entry points in the ``lsst.images.schemas`` group are read as well, when ``tadpl.schemas`` has no provider for a schema.
That is the group ``lsst.images`` defined for this purpose when it contained the serialization framework.
New code should use ``tadpl.schemas``.

Butler read parameters
======================

The ``tadpl.parameter_coercers`` group lets the butler formatter, ``tadpl.formatters.GenericFormatter``, accept a read parameter whose value is of a type defined by another package.
The name of the entry point is the name of the parameter.
Its value is a callable that takes the value the caller gave and returns the value converted to the type ``tadpl`` expects, or `NotImplemented` if it does not know how to convert it:

.. code-block:: toml

   [project.entry-points."tadpl.parameter_coercers"]
   bbox = "my_package._boxes:coerce_my_box"

The only parameter that is converted this way is ``bbox``, which has to become a `Box`.
``lsst.images`` uses this to let ``bbox`` be an ``lsst.geom.Box2I``.

Fixture minifiers
=================

The ``tadpl.minifiers`` group provides the functions that ``tadpl-admin minify`` uses to cut an object read from a real file down to the size of a test fixture.
The name of the entry point is the name of the schema it handles.
Its value is a callable that takes the object read from the file and returns a small object of the same type:

.. code-block:: toml

   [project.entry-points."tadpl.minifiers"]
   my_image = "my_package.fixtures:minify_my_image"

See :ref:`tadpl-schema-fixtures` for how fixtures made this way are used.

Admin commands
==============

The ``tadpl.cli`` group adds subcommands to :doc:`tadpl-admin <admin-cli>`.
The value of an entry point is a callable that takes no arguments and returns the ``click.Command`` objects its package provides; the name of the entry point is not used:

.. code-block:: toml

   [project.entry-points."tadpl.cli"]
   my-package = "my_package.cli:get_commands"

A command can only be provided by one package, ``tadpl`` included.
A package whose commands cannot be loaded is skipped with a warning, so that it cannot stop the other commands from working.
