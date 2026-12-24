.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_data_model:

Data model
==========

Celeritas contains abstractions for platform-portable data structures.
The core guidelines for the Celeritas data model are:

- Reuse the same code for CPU, CUDA, and HIP.
- Cleanly separate shared data (i.e., model parameters) from *state* data
  (often one item per in-flight track).
- Use a data-oriented model to separate data storage from execution.
- Encapsulate data access with polymorphic "views" that can combine shared data,
  state data, and algorithms.
- Isolate both data and execution from different Celeritas components.
- Provide extension points for users to add data in their own applications
  without requiring upstream Celeritas changes.

.. toctree::
   :maxdepth: 2

   data-model/params-state-view.rst
   data-model/opaque-id-records.rst
   data-model/collections.rst
   data-model/collection-groups.rst
   data-model/containers.rst
   data-model/aux-data.rst
   data-model/ldg.rst
