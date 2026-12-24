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

Rules
^^^^^

- A record is plain data with public members and no virtual functions or
  owning pointers, so that it can be copied byte-for-byte to the device.
- It is independent of ownership and memory space.
  It never holds a :cpp:class:`~celeritas::Collection` (that would be a collection group), only
  indices such as :cpp:type:`~celeritas::ItemRange` and :cpp:class:`~celeritas::ItemMap` into collections that are
  stored alongside it.
- Members are usually default-initialized to a null/invalid state, and a
  record often defines ``explicit operator bool`` to check that it has been
  assigned and is internally consistent.
- Derived ("computed") quantities may be stored in the record to avoid
  recalculating them on device.
- A record must not define an ``ldg`` overload (see :ref:`api_ldg`).
  Its *members* may (e.g., :cpp:type:`~celeritas::ItemRange`).
- A record is not an algorithm.
  Behavior belongs in a view or other class that wraps the record.

Records are distinguished from the other data classes by size and granularity.
A *data struct* (``FooParamsData``, ``FooStateData``) is templated on
:cpp:enum:`~celeritas::Ownership` and :cpp:enum:`~celeritas::MemSpace` and aggregates many collections, which hold
records and other values (see :ref:`api_collection_groups`).
A *scalars struct* holds problem-wide values.
A *record* describes a single item within a collection.

Records that reference variable-length data store an :cpp:type:`~celeritas::ItemRange` or
:cpp:class:`~celeritas::ItemMap` into a collection owned by the enclosing data struct, and records
can nest other records by value or reference them by :cpp:type:`~celeritas::ItemId`.
Many examples exist throughout the code base.
