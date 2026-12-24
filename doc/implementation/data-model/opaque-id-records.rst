.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_opaque_id_records:

Opaque IDs and records
======================

Records and opaque IDs are fundamental to Celeritas' platform portability and
software infrastructure.
Together they enable access to complex data objects using integers, rather than
pointers, for easy and safe data management across host/device boundaries.

.. _opaqueid:

OpaqueId
--------

.. doxygenclass:: celeritas::OpaqueId
.. doxygenvariable:: celeritas::nullid
.. doxygenfunction:: celeritas::id_cast
.. doxygentypedef:: celeritas::MakeSize_t

.. _api_records:

Records
-------

A *record* is a basic unit of the Celeritas data model: a small, fixed-size,
trivially copyable struct that describes *one* item (a material, a grid, a
volume, a transform).
Records are the ``T`` in ``Collection<T, W, M>``, and are referenced by an
``OpaqueId<Record>`` or ``ItemId<Record>``.


A record **must** be trivially copyable to move it byte-for-byte to the device.

- It contains trivial data with only public, device-friendly member data.
- It has no virtual functions or pointers of any kind.
- It is independent of ownership and memory space, but it can be templated on
  type.
- It must not define an ``ldg`` overload (see :ref:`api_ldg`), but
  its *members* may (e.g., :cpp:type:`~celeritas::ItemRange`).

As conventions:

- Members are default-initialized to a null/invalid state.
- A records defines ``explicit operator bool`` to check that it has been
  assigned and is internally consistent.
- Avoid helper functions that perform computation: a record is not an algorithm.
  Behavior belongs in a view or other class that wraps the record.

Items, ranges, and maps
-----------------------

Records that reference variable-length data store an :cpp:type:`~celeritas::ItemRange` or
:cpp:class:`~celeritas::ItemMap` into a collection owned by the enclosing data struct, and records
can nest other records by value or reference them by :cpp:type:`~celeritas::ItemId`.

.. doxygentypedef:: celeritas::ItemId
.. doxygentypedef:: celeritas::ItemRange
.. doxygenclass:: celeritas::ItemMap
