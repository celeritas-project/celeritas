.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_collection_groups:

Collection groups and data stores
=================================

By convention, groups of :ref:`collections <api_collections>` comprising the
data for a single class or subsystem (such as ``RayleighInteractor`` or
``Physics``) are stored in a helper struct suffixed with ``Data``.
Related groups of collections are stored in a header file named ``*Data.hh``.
For cases where there is both persistent data (problem-specific parameters) and
transient data (track-specific states), the collections must be grouped into
two separate classes.

``StateData``
  Mutable and never directly copied between host and device.
  Its data collections are typically accessed by thread ID.

``ParamsData``
  Immutable and always "mirrored" on both host and device.
  Sometimes it is sensible to partition ``ParamsData`` into discrete helper
  structs (stored by value), each with a group of collections, and perhaps
  another struct that has non-templated scalars (since the default assignment
  operator is less work than manually copying scalars in a templated assignment
  operator).

Requirements
------------

A *collection group* has the following requirements to be compatible with the
:cpp:class:`~celeritas::ParamsDataStore` (for "params" collection groups), :cpp:class:`~celeritas::StateDataStore` (for
"state" collection groups), and other such helper classes:

- Be a struct templated with ``template<Ownership W, MemSpace M>``
- Contain only Collection objects and trivially copyable structs
- Define an ``operator bool`` that is true if and only if the class data is
  assigned and consistent
- Define a *templated* assignment operator on "other" :cpp:enum:`~celeritas::Ownership` and
  :cpp:enum:`~celeritas::MemSpace` which assigns every member to the right-hand-side's member

Additionally, a ``StateData`` collection group must define:

- A member function ``size()`` returning the number of entries (i.e. number of
  threads)
- A free function ``resize`` with one of three signatures:

.. code-block:: cpp

   void resize(
       StateData<Ownership::value, M>* data,
       HostCRef<ParamsData> const& params,
       StreamId stream,
       size_type size);
   // or...
   void resize(
       StateData<Ownership::value, M>* data,
       HostCRef<ParamsData> const& params,
       size_type size);
   // or...
   void resize(
       StateData<Ownership::value, M>* data,
       size_type size);

Examples
--------

See ``ParticleParamsData`` and ``ParticleStateData`` for minimal examples of
using collections.
The ``MaterialParamsData`` demonstrates additional complexity by having a
multi-level data hierarchy, and ``MaterialStateData`` has a resize function that
uses params data.
``PhysicsParamsData`` is a very complex example, and ``VecgeomParamsData``
demonstrates how to use template specialization to adapt Collections to another
codebase with a different convention for host-device portability.

Data stores
-----------

The data stores own a collection group and provide references to it in each
memory space.
They should generally be an implementation detail of params and state
classes.

.. doxygenclass:: celeritas::ParamsDataStore
.. doxygenclass:: celeritas::StateDataStore
