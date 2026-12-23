LArSoft workflow example
========================

This example assumes that:

- A suitable Apptainer container has been activated (see :ref:`apptainer_env`)
  if necessary (UPS or non-FNAL machine),
- DUNESW has been loaded via Spack (see :ref:`fnal_spack`) or UPS (see
  :ref:`build_ups`),
- Celeritas has been installed against a compatible LArSoft version, and
- Celeritas environment variables have been loaded (see :ref:`plugins_larsoft`).

Summary
-------

This sequence of commands generate analysis files for Celeritas and the LArSim
fast simulation using a single GENIE-generated event.
The included ``run.sh`` script executes all the following steps, where ``EXAMPLE_DIR``
is :file:`example/larceler` inside the Celeritas source dir.

.. literalinclude:: ../../example/larceler/run.sh
   :language: sh
   :start-at: # Set up environment

Optical simulation setup
------------------------

This example uses a script to download and patch an official DUNE gdml file:

.. literalinclude:: ../../example/larceler/setup-dune-gdml.sh
   :language: sh
   :start-at: # Download and patch

the first patch adds optical properties:

.. literalinclude:: ../../example/larceler/dune10kt-optical.patch
   :language: diff

The second patch tags the ``volOpDetSensitive`` volumes as Geant4 sensitive detectors.
The third patch replaces all placements of the ``volTPCInner1`` logical volume
with the identical ``"volTPCInner0`` logical volume. This reduces the number of
ORANGE universes in the problem by four, as ``volTPCInner1`` and its U, V, and Z
wire plane children are no longer build, reducing runtime memory requirements.

Overview
--------

The set of FHiCL job files in this example can

- produce neutrino events with GENIE,
- simulate the energy deposition in LAr with Geant4,
- propagate optical photons via fast simulation and Celeritas, and
- generate analysis files.

The flow chart :numref:`fig-larsim` shows every step of the workflow,
their respective ``fcl`` job file, along with the generated data type and
their module label.

.. _fig-larsim:

.. figure:: /_static/dot/larsim.*
   :align: center
   :width: 80%

   LArSoft workflow and FHiCL file descriptions.

The next sections describe each component and their invocation, as well
as a description of setting up a ``dunesw`` environment with native
(non-spack) CUDA.

Generating GENIE samples
------------------------

- Default
  `prodgenie_nu_dune10kt.fcl <https://internal.dunescience.org/doxygen/prodgenie__nu__dune10kt__1x2x6_8fcl_source.html>`__,
  which is in your ``PATH`` through ``dunesw``.

.. code:: console

   $ lar -c prodgenie_nu_dune10kt_1x2x6.fcl -n 1 -o genie-output.root

- If ``-n`` is not used, the default number of events is set to 10
  (defined upstream in
  `prodgenie_common_dunefd.fcl <https://internal.dunescience.org/doxygen/prodgenie__common__dunefd_8fcl_source.html>`__).
- The GENIE input configuration is also upstream, at
  `genie_dune.fcl <https://internal.dunescience.org/doxygen/genie__dune_8fcl_source.html>`__
  (see ``Configurations for 1x2x6 geometry``).

Running LArG4 + IonAndScint
---------------------------

- Use local ``larg4_dune10kt_1x2x6.fcl`` file.
- To loop over a subset of events, replace ``-s`` by
  ``-n [num_events]``.
- The GDML input geometry in ``LArG4`` should **not** tag Arapucas as
  ``SensDet``, because this Geant4 run is only gathering step data inside the
  TPC, and not tracking photons to the PD.

.. code:: sh

   $ lar -c larg4_dune10kt_1x2x6.fcl -s genie-output.root -o larg4-output.root

.. _run_lar_optical:

Running optical simulations
---------------------------

- Use local ``opticalsim*.fcl`` files.
- To loop over a subset of events, replace ``-s`` with ``-n [num_events]``.

Fast simulation
^^^^^^^^^^^^^^^

.. code:: console

   $ lar -c opticalsim_dune10kt_1x2x6.fcl -s larg4-output.root -o fastsim-output.root

Celeritas
^^^^^^^^^

.. code:: console

   $ lar -c opticalsim_celeritas_dune10kt_1x2x6.fcl -s larg4-output.root -o celeritas-output.root

By default, Celeritas will run on CPU. See documentation in the
``opticalsim_celeritas_dune10kt_1x2x6.fcl`` file to toggle GPU execution.

Celeritas geometry requires correct optical material information and correct
``SensDet`` data assigned to the Arapucas.

Generating analysis files from the optical simulation
-----------------------------------------------------

.. code:: console

   $ lar -c pdsimana_job.fcl -s fastsim-output.root
   $ lar -c pdsimana_job.fcl -s celeritas-output.root

- Use local ``pdsimana_job.fcl`` file (in ``src/larceler``).
- To loop over a subset of events, replace ``-s`` by
  ``-n [num_events]``.
- Optional ``-T filename.root``: Overrides the default analyzer output file
  naming scheme, updating the ``services.TFileServices.fileName`` field. This is
  equivalent to passing the full
  ``--services.TFileService.fileName=my-output.root`` path directly to ``lar``.
- As noted in the ``pdsimana.fcl`` documentation, the
  ``PDModuleLabel: "PDSim"`` in ``pdsimana.fcl`` is correct if
  optical simulation is generated with the local ``*optical*.fcl``
  files (which define "PDSim" as the name of the producer).
  If fast simulation is generated from a default LArSoft ``fcl``
  job, that will likely be ``PDFastSim``.

.. note::

   The ``art`` workflow stores the module labels as part of the object naming
   convention inside an ``art::Event`` object.
   If unsure about what label to use while trying to load an object type in
   ``PDSimAna``, you can view it directly on ROOT.
   E.g., for ``SimEnergyDeposits`` objects, the ``IonAndScint`` label is shown
   as part of the branch name:

   .. code:: none

      $ root art-file.root
      root[1] Events->Print()
      .
      .
      .
      *............................................................................*
      *Br   21 :sim::SimEnergyDeposits_IonAndScint__geantionandscint.obj :         *
      *         | vector<sim::SimEnergyDeposit>                                    *
      *Entries :       10 : Total  Size=   61060255 bytes  File Size  =   30434130 *
      *Baskets :       10 : Basket Size=      16384 bytes  Compression=   2.01     *
      *............................................................................*
      .
      .
      .

.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0
