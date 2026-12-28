.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_ldg:

Device optimization: cached loading
===================================

On GPUs, reading from global memory through the L1/texture cache can improve
throughput when many threads access the same address.
The ``__ldg`` intrinsic (CUDA/HIP) performs such a cached load, using
L1/texture memory rather than the ordinary data cache.
The hardware contract is that the pointed-to memory must be *read-only* for the
lifetime of the kernel; this is generally true for *params* data (physics
tables, geometry) but not for *state* data.
On the host the ``ldg`` family of functions falls back to a plain dereference,
so no special-casing is needed in caller code.
Because ``ldg`` is only for *read-only* addresses in *global memory*, all
arguments *must* match only ``const_pointer`` types.

.. doxygenfunction:: celeritas::ldg

Scalar values
-------------

Pass a const pointer to any supported type to the one-argument ``ldg``:

.. code-block:: cpp

   real_type energy = ldg(&record.energy);
   MaterialId mat = ldg(&record.material);  // OpaqueId supported

Built-in implementations cover:

- arithmetic types (identity, the default),
- enum types (reinterpret-cast to the underlying integer),
- :cpp:class:`~celeritas::OpaqueId` (pointer to the underlying index ``T``),
- ``Quantity`` (pointer to the underlying value ``T``),
- :cpp:class:`~celeritas::Array` (successive loads to each element).

Spans and collections
---------------------

``LdgSpan<T const>`` (from ``corecel/cont/LdgSpan.hh``) is an alias for
:cpp:class:`~celeritas::Span` whose iterator triggers ``__ldg`` on every element access.
Use it as you would any ordinary span:

.. code-block:: cpp

   LdgSpan<real_type const> energies = params.get_energies();
   for (real_type e : energies)  // each read uses __ldg
       process(e);

.. doxygentypedef:: celeritas::LdgSpan

A ``Collection<T, Ownership::const_reference, MemSpace::device>`` returns
:cpp:type:`~celeritas::LdgSpan` automatically when the element type supports ``ldg``, so View
classes built on device ``const_reference`` collections benefit without any
extra work.
Records are loaded one member at a time through :cpp:class:`~celeritas::ConstRefPolicy` (see
:ref:`api_records`).

Extending ldg to a new type
---------------------------

The ``ldg`` function is found by argument-dependent lookup (ADL).
Implement a ``friend`` function ``ldg`` that takes a const pointer and returns a
value:

.. code-block:: cpp

   template<class T>
   class MyClass
   {
     public:
       CELER_CONSTEXPR_FUNCTION friend MyClass ldg(MyClass const* m)
       {
           return MyClass{ldg(&m->value_)};
       }

     private:
       T value_;
   };

See :cpp:class:`~celeritas::OpaqueId`, ``Quantity`` and :cpp:class:`~celeritas::Array` for examples.

Implementation details
----------------------

``detail::LdgWrapper<T const>`` is a thin proxy (similar to
``std::reference_wrapper``) that stores a ``const`` pointer and implicitly
converts to the value type by calling ``ldg``.
The result is always a *value*, not a reference, and the load goes through
``__ldg`` on device.

``detail::LdgIterator<T const>`` is a random-access iterator whose
``operator*`` returns an ``LdgWrapper``.
Wrapping it in :cpp:class:`~celeritas::Span` yields :cpp:type:`~celeritas::LdgSpan`: range-for loops and standard
algorithms transparently trigger ``__ldg`` on every element access without
requiring any change at the call site.
