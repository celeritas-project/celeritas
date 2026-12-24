.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_data_model:

Data model
==========

Data *storage* must be isolated from data *use* for any code that is to run on
the device. This
allows low-level physics classes to operate on references to data using the
exact same device/host code. Furthermore, state data (one per track) and
shared data (definitions, persistent data, model data) should be separately
allocated and managed.

.. toctree::
   :maxdepth: 2

   data-model/params-state-view.rst
   data-model/opaque-id-records.rst
   data-model/collections.rst
   data-model/collection-groups.rst
   data-model/containers.rst
   data-model/aux-data.rst
   data-model/ldg.rst
