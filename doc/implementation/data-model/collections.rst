.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_collections:

Collections
===========

The :cpp:class:`~celeritas::Collection` manages data allocation and transfer between CPU and GPU.
Its primary design goal is facilitating construction of deeply hierarchical
data on host at setup time and seamlessly copying to device.
The templated ``T`` must be trivially copyable and destructable: either a
fundamental data type or a struct of such types.

.. note::
  Some classes in external libraries, such as rocrand's state types and
  VecGeom's NavTuple types, are *essentially* trivial but implement null-op
  destructors or optimized copy constructors.
  We allow specialization through the ``celeritas::IsTriviallyCopyable`` class,
  which is used in the ``is_trivially_copyable_v`` static assertion in
  :cpp:class:`~celeritas::Collection`.

An individual item in a ``Collection<T>`` can be accessed with ``ItemId<T>``,
a contiguous subset of items are accessed with ``ItemRange<T>``, and the
entirety of the data are accessed with ``all_items``.
All three of these classes are trivially copyable, so they can be embedded in
structs (:ref:`records <api_records>`) that can be managed by a Collection.
A group of Collections, one for each data type, can therefore be trivially
copied to the GPU to enable arbitrarily deep and complex data hierarchies (see
:ref:`api_collection_groups`).

Data are constructed incrementally on the host, then copied (along with their
associated :cpp:type:`~celeritas::ItemRange`) to device.
Setup code on the host extends the Collection with a series of vectors, the
addition of which returns an :cpp:type:`~celeritas::ItemRange` that returns the equivalent data on
host or device.
This methodology allows complex nested data structures to be built up quickly
at setup time without knowing the size requirements beforehand.

Items, ranges, and maps
-----------------------

A common paradigm for managing host-device data is to have a small fixed-size
struct called a :ref:`record <api_records>` that contains attributes about an
item.
These often need to reference a variable-sized range of data and do so by
storing an :cpp:type:`~celeritas::ItemRange` or :cpp:class:`~celeritas::ItemMap`.
These two types are offsets into "backend" data stored by a collection group.

.. doxygentypedef:: celeritas::ItemId
.. doxygentypedef:: celeritas::ItemRange
.. doxygenclass:: celeritas::ItemMap

.. doxygenvariable:: celeritas::all_items

Collection
----------

Host-device functions and classes should use :cpp:class:`~celeritas::Collection` with a ``reference``
or ``const_reference`` ownership, and the ``MemSpace::native`` type.
See :ref:`api_params_state_view` for a description of the memory spaces and
ownership enumerations.

.. doxygenclass:: celeritas::Collection
