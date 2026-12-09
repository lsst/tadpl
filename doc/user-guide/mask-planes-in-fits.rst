.. py:currentmodule:: tadpl

.. _mask-planes-in-fits:

Mask Planes in FITS Headers
===========================

A FITS file holds a mask as an integer image in which each bit of a pixel is one mask plane.
The header of that image says which bit belongs to which plane.
This package writes one convention for those header cards and reads two.

The ``MSKN`` convention
-----------------------

A mask written by this package describes each plane with three cards, in which ``nnnn`` is the zero-padded number of the plane within the HDU:

``MSKNnnnn``
    The name of the plane.

``MSKMnnnn``
    The integer bitmask that selects the plane, which is always ``1 << n``.

``MSKDnnnn``
    The description of the plane.

For example:

.. code-block:: text

   MSKN0000= 'BAD     '           / Name for mask plane 0.
   MSKM0000=                    1 / Bitmask for plane n=0; always 1<<n.
   MSKD0000= 'Bad pixel in the instrument, including bad amplifiers.'

The mask image has 32-bit signed pixels, so one HDU describes at most 31 planes.
A mask with more planes is written as more than one HDU, each with cards numbered from zero.

The cards are written by `MaskSchema.update_header` and read by `MaskSchema.from_fits_header`.
A file written by this package also records the planes in its JSON tree, and that is what `~tadpl.serialization.read_archive` uses.
The cards are there for software that does not read the tree, and for a file from which the tree has been removed, such as an image cutout.

The ``MP_`` convention
----------------------

`lsst.afw.image.Mask.writeFits` describes each plane with a single card.
The keyword is ``MP_`` followed by the name of the plane, and the value is the index of the bit, so the bitmask that selects the plane is ``1 << value``.
A keyword longer than eight characters is written with the ``HIERARCH`` convention:

.. code-block:: text

   MP_BAD  =                    0
   MP_SAT  =                    1
   HIERARCH MP_DETECTED =       5
   HIERARCH MP_DETECTED_NEGATIVE = 6

These cards carry no descriptions.
The bit given to a plane can differ from one file to the next, so a reader has to take it from the cards and not from a fixed table.

Reading a mask described by ``MP_`` cards
-----------------------------------------

`Mask.read_legacy`, `MaskedImage.read_legacy` and `MaskedImage.from_hdu_list` read both conventions.
They use the ``MSKN`` cards when the mask HDU has any, and the ``MP_`` cards otherwise.

An ``MP_`` card gives only a name, so each plane is turned into a `MaskPlane` through a *plane map*: a mapping from the name in the file to the `MaskPlane`, with its name and description, that the plane becomes.
The two ``read_legacy`` methods take the map as their ``plane_map`` argument.
When no map is given, which is always the case for `MaskedImage.from_hdu_list`, one of the maps for Rubin Observatory data products is chosen from the names in the file; `get_legacy_visit_image_mask_planes` is the one used when nothing identifies another.
Pass a ``plane_map`` to read a file whose planes those maps do not describe.

The planes of the new mask are in the order of the map, so a plane does not in general keep the bit it had in the file.
A plane that the map does not name is dropped, and the read raises `RuntimeError` if any pixel has that plane set.

Migration to the ``MSKN`` convention
------------------------------------

A mask that was read from ``MP_`` cards is written with ``MSKN`` cards, like any other mask.
What becomes of the ``MP_`` cards depends on how the mask was read:

- The ``read_legacy`` methods remove them, so the file that is written has ``MSKN`` cards only.
- `MaskedImage.from_hdu_list` keeps them, for software that reads only ``MP_`` cards, and sets each to the bit its plane has in the new mask.
  The cards of planes that were dropped are removed.
  The file that is written has both sets of cards, and they agree.
- `~tadpl.serialization.read_archive` removes any ``MP_`` cards from a file written by this package, because it takes the planes from the JSON tree.
  Writing the result gives ``MSKN`` cards only.

This package never adds ``MP_`` cards to a mask that did not have them when it was read.
