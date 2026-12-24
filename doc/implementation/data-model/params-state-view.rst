.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_params_state_view:

Params, states, and views
=========================

Params
  Provide a host-side interface to manage and provide access to constant shared
  GPU data, usually model parameters or the like.
  The Params class itself can only be accessed via host code.
  A params class can contain metadata (string names, etc.) suitable for
  host-side debug output and for helping related classes convert from
  user-friendly input (e.g. particle name) to device-friendly IDs (e.g.,
  particle ID).
  These classes should inherit from the ``ParamsDataInterface`` class to define
  uniform helper methods and types and will often implement the data storage by
  using :cpp:class:`~celeritas::ParamsDataStore`.

State
  Thread-local data specifying the state of a single particle track with
  respect to a corresponding params class (``FooParams``).
  In the main Celeritas stepping loop, all state data is managed via the
  ``CoreState`` class.

View
  Device-friendly class that provides read and/or write access to shared and
  local state data.
  The name is in the spirit of ``std::string_view``, which adds functionality
  to non-owned data.
  It combines the state variables and model parameters into a single class.
  The constructor always takes const references to ParamsData and StateData as
  well as the track slot ID.
  It encapsulates the storage/layout of the state and parameters, as well as
  what (if any) data is cached in the state.

.. hint::

   Consider the following example.

   All SM physics particles share a common set of properties such as mass and
   charge, and each instance of particle has a particular set of
   associated variables such as kinetic energy.
   The shared data (SM parameters) reside in ``ParticleParams``, and the
   particle track properties are stored as part of the core state.

   A separate class, the ``ParticleTrackView``, is instantiated with a
   specific thread ID so that it acts as an accessor to the
   stored data for a particular track.
   It can calculate properties that depend on both the state and parameters.
   For example, momentum depends on both the mass of a particle (constant, set
   by the model) and the speed (variable, depends on particle track state).

Memory space and ownership
--------------------------

Data classes that will be used on both host and device are templated on two
enumerations that describe *where* the data lives and *who* manages it.

.. doxygenenum:: celeritas::MemSpace
   :no-link:
.. doxygenenum:: celeritas::Ownership
   :no-link:

``MemSpace::host`` and ``MemSpace::device`` refer to CPU and GPU memory,
respectively.
The ``MemSpace::mapped`` space is accessible from both, but it uses "pinned"
host memory and every access from device code to a changed page requires a
slow transfer.
Use it only for asynchronous operations, on integrated GPU architectures, or
for a single coalesced read or write from device code.
The ``MemSpace::native`` alias is ``device`` when compiling CUDA or HIP source
files and ``host`` otherwise.
Host-device code should use ``native`` so that a single source file does not
have to compile separate host and device versions of a kernel.

``Ownership::value`` data are managed by the object itself, such as a
``std::vector`` on the host or a device allocation.
``Ownership::reference`` is a mutable reference to such data (used for
states), and ``Ownership::const_reference`` is an immutable reference
(used for params).
A ``const_reference`` to device data is accessed through ``ldg`` (see
:ref:`api_ldg`), so such references must be used *only* for shared data that is
immutable after creation.
A ``reference`` returns *mutable* pointers even when the object itself is
const.

The templated type aliases ``HostVal``, ``HostCRef``, ``DeviceRef``,
``NativeRef``, etc. are useful shorthand for functions that are specialized on
the memory space or ownership.
