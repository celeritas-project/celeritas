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
- A record must not define an ``ldg`` overload (see :ref:`api_ldg`).
  Its *members* may (e.g., :cpp:type:`~celeritas::ItemRange`), and they are loaded through ``ldg``
  when the record is accessed through a :cpp:class:`~celeritas::ConstRefPolicy`.
- Avoid helper functions that perform computation: a record is not an algorithm.
  Behavior belongs in a view or in a class templated on :cpp:enum:`~celeritas::Ownership`, which
  wraps the record in a policy (see below).

Items, ranges, and maps
-----------------------

Records that reference variable-length data store an :cpp:type:`~celeritas::ItemRange` or
:cpp:class:`~celeritas::ItemMap` into a collection owned by the enclosing data struct, and records
can nest other records by value or reference them by :cpp:type:`~celeritas::ItemId`.
.. doxygentypedef:: celeritas::ItemId
.. doxygentypedef:: celeritas::ItemRange
.. doxygenclass:: celeritas::ItemMap

Policies for record access
--------------------------

A class that implements its algorithms once but must work both at setup time
and on device is templated on an :cpp:enum:`~celeritas::Ownership` and stores a record in a
*policy* chosen by ``RecordPolicy_t``.

``Ownership::value``
  Uses :cpp:class:`~celeritas::OwningPolicy`, which stores a copy of the record.
  The object is self-contained, copyable, and comparable, so it can be built on
  the host, put in a ``std::variant``, and exported with ``record()``.

``Ownership::const_reference``
  Uses :cpp:class:`~celeritas::ConstRefPolicy`, which is a single pointer to a record in params
  data.
  Each member access is a cached read through ``ldg``, so only the members
  that the algorithm needs are loaded.

Both policies implement ``get(&Record::member)`` (a reference for owning, a
loaded value for reference) and are constructed from a record.
A record that is a composition of other records (a member that is itself a
record) is navigated, to any depth, with ``sub(&Record::sub)``, which returns a
policy for the sub-record that shares the same pointer.
A runtime object can therefore expose component views (a rotation and a
translation of a transformation) without storing more than one pointer.

Members may have their own ``ldg`` overload (e.g., :cpp:type:`~celeritas::ItemRange`), which is
used when they are loaded.
Records themselves must not define ``ldg``.

.. doxygenclass:: celeritas::OwningPolicy
.. doxygenclass:: celeritas::ConstRefPolicy
.. doxygenstruct:: celeritas::RecordPolicy

Backed policies
^^^^^^^^^^^^^^^

A record that contains an :cpp:type:`~celeritas::ItemRange` cannot be resolved by the record alone:
it needs the collection that the range indexes.
The *backed policies* (``BackedPolicy_t``) always sit on a *group*, a struct
templated on :cpp:enum:`~celeritas::Ownership` and :cpp:enum:`~celeritas::MemSpace` that holds:

- a ``Collection<Record>`` named ``records``, and
- a function ``items(ItemRange<T>)`` that returns a span of the items
  (loaded with ``ldg`` for const references).

The record is the same trivially copyable type in both cases, so records can be
stored in collections and copied to the device.

``Ownership::value``
  Uses :cpp:class:`~celeritas::OwningBackedPolicy`, which owns a host group containing exactly one
  record.
  It is built by moving in a group that was filled by the same inserter that
  fills params, so setup objects and params share one construction path.
  Owning types can be stored in a ``std::variant`` and moved around at setup
  time.

``Ownership::const_reference``
  Uses :cpp:class:`~celeritas::ConstRefBackedPolicy`, which stores a pointer to the params group and
  the record's :cpp:type:`~celeritas::ItemId`.

Both implement ``get(&Record::member)`` and ``items(&Record::range)``, which
loads the range member and resolves it to a span.
Unlike :cpp:class:`~celeritas::ConstRefPolicy` they have no ``sub``, since a sub-record would need a
second pointer.
See ``test/corecel/data/BackedPolicy.test.cc`` for a minimal example of a flat
(uniform) grid using ``RecordPolicy_t`` and a collection-backed (nonuniform)
grid using ``BackedPolicy_t``.
Each defines only ``size`` and ``operator[]``, and uses the same algorithm class
for both ownerships.

.. doxygenclass:: celeritas::OwningBackedPolicy
.. doxygenclass:: celeritas::ConstRefBackedPolicy
.. doxygenstruct:: celeritas::BackedPolicy
