.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _api_auxiliary_data:

Auxiliary data
==============

Users and other parts of the code can add their own shared and stream-local
(i.e., thread-local) data to Celeritas using the
:cpp:class:`celeritas::AuxParamsInterface` and
:cpp:class:`celeritas::AuxStateInterface` classes, accessed through the
:cpp:class:`celeritas::AuxParamsRegistry` and
:cpp:class:`celeritas::AuxStateVec` classes, respectively.

.. doxygenclass:: celeritas::AuxParamsInterface
.. doxygenclass:: celeritas::AuxStateInterface
.. doxygenclass:: celeritas::AuxParamsRegistry
.. doxygenclass:: celeritas::AuxStateVec

Auxiliary collection groups
---------------------------

.. doxygenclass:: celeritas::AuxParams
