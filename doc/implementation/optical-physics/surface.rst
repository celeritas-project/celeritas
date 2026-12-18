.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _surface:

Surface physics
===============

Optical photons have special interactions at material boundaries,
specified by user-provided surface properties or the adjacent bulk material
properties.

.. doxygenclass:: celeritas::optical::SurfacePhysicsParams

.. doxygenenum:: celeritas::optical::SurfacePhysicsOrder

.. doxygenclass:: celeritas::optical::SurfacePhysicsView

.. _surface_boundary_init:

Boundary initialization
-----------------------

Users can define "boundary" and "interface" surfaces representing,
respectively, the entire boundary of a volume (all points where it touches the
parent or child volumes) and the common face between two adjacent volume
instances.  See :ref:`api_geometry` for a discussion of these definitions and
:ref:`api_geant4_geo` for their translation from Geant4.

.. doxygenclass:: celeritas::optical::VolumeSurfaceSelector

.. _surface_roughness:

Roughness
---------

Surface normals are defined by the track position in the geometry. Corrections
may be applied to the geometric (macroscopic) surface normal by sampling from a
"microfacet distribution" to account for the roughness of the surface.

.. doxygenclass:: celeritas::optical::SmearRoughnessSampler
.. doxygenclass:: celeritas::optical::GaussianRoughnessSampler

These samplers may use rejection based on the macroscopic surface normal.

.. doxygenclass:: celeritas::optical::EnteringSurfaceNormalSampler

.. _surface_reflectivity:

Reflectivity
------------

To support custom overrides of standard surface physics, Geant4 allows surfaces
to have user-defined grids which determine the frequency at which optical
photons should bypass the surface. A transmittance value greater than zero
allows photons to be transmitted across the surface without change, bypassing
all surface interactions. A reflectivity value below one allows photons to be
absorbed directly on the surface.

While Celeritas supports these grid-based overrides for Geant4 compatibility,
similar effects for most use cases may be achieved by using Celeritas-specific
roughness and interaction models without the need to specify dummy values.

.. doxygenclass:: celeritas::optical::GridReflectivityModel
.. doxygenclass:: celeritas::optical::FresnelReflectivityModel

The Davis grid reflectivity is a probability of reflection that is constant in
each bin of the incidence angle, as in Geant4's Davis model
:cite:`roncali-simulationlight-2013,roncali-integratedmodel-2017`. The step
only selects ``interact`` or ``refract``; a later interaction model uses the
choice.

.. doxygenclass:: celeritas::optical::DavisGridReflectivityModel

.. _optical_lookup_table_model:

Look-up tables
--------------

Geant4's Davis tables come from light tracked on the measured topography of a
crystal surface :cite:`roncali-simulationlight-2013`. The sign conventions and
the stored precision are documented with the input,
:cpp:struct:`celeritas::inp::SurfaceLookupTable`.

Whether a photon is reflected or transmitted is decided by the reflectivity
step, for example the Davis grid reflectivity above; the table only gives the
direction. After that step the interaction model samples the outgoing
direction from the table. For incidence in bin :math:`i`, a table gives for
each section :math:`X` (:math:`R` for reflection, :math:`T` for transmission)
the weighted distribution

.. math::

   f^X_i(\mathbf{\Omega}') = \sum_{k=1}^{N^X_i}
     \frac{w^X_{i,k}}{\sum_j w^X_{i,j}}
     \delta(\mathbf{\Omega}' - \mathbf{\Omega}^X_{i,k}) \,,

where :math:`N^X_i` is the number of stored directions
:math:`\mathbf{\Omega}^X_{i,k}` of bin :math:`i` with weights :math:`w^X_{i,k}`
(the input ``Direction::weight``, equal for Davis tables). The surface kernel
of a Davis table is

.. math::

   p_s(\mathbf{\Omega} \to \mathbf{\Omega}', \lambda \to \lambda')
   = \delta(\lambda' - \lambda) \left[
     R_i \, f^R_i(\mathbf{\Omega}')
     + (1 - R_i) \, f^T_i(\mathbf{\Omega}')
   \right],

and that of an LBNL table, which has no transmitted directions, is

.. math::

   p_s(\mathbf{\Omega} \to \mathbf{\Omega}', \lambda \to \lambda')
   = \delta(\lambda' - \lambda) \, R_i \, f^R_i(\mathbf{\Omega}') \,.

Here :math:`R_i` is the probability of reflection that the reflectivity step
gives at the incidence angle of bin :math:`i` (for Davis surfaces, the Davis
grid reflectivity above, which has no angle grid of its own). The bin
:math:`i` is selected by the incidence angle as described with the input. The
directions are relative to the surface normal pointing into the incident
medium: the polar angle is measured from that normal and the azimuth from the
forward in-plane direction. Every reflection bin has a direction
(:math:`N^R_i > 0`); a transmission bin with no direction (:math:`N^T_i = 0`)
must never be reached, which holds if :math:`R_i = 1` in it. A photon for which
the reflectivity step returns ``interact`` is reflected into a direction of the
reflection table, and a photon for which it returns ``refract`` is transmitted
into a direction of the transmission table. For a table with no transmitted
directions (the Davis ``Detector`` finish), a photon for which the reflectivity
step returns ``refract`` is absorbed. For an LBNL table, the reflectivity step
(the grid reflectivity) transmits a photon without change or absorbs it, so the
:math:`(1 - R_i)` term (here the unchanged transmission and the absorption)
belongs to the reflectivity step.
The tables do not depend on the
wavelength, the kernel has no separate refraction term (the transmitted
directions already include refraction by the rough surface), and the
refractive indices of the adjacent materials are not used: the tables are
valid for the material pair they were computed for.

Only the Davis grid reflectivity returns ``refract``, which selects the
transmission table.

The tables of Geant4's Davis model are imported into this form, see
:ref:`optical_davis_properties`, and the LBNL tables, which are measured
reflectance distributions :cite:`janecek-simulatingscintillator-2010`, see
:ref:`optical_lbnl_properties`.

.. _surface_interaction:

Interaction
-----------

Interactions are sampled from models describing the distributions of absorption,
reflection, and refraction on the surface.

.. doxygenclass:: celeritas::optical::FresnelCalculator
.. doxygenclass:: celeritas::optical::ReflectionFormCalculator
.. doxygenclass:: celeritas::optical::DielectricInteractor
.. doxygenstruct:: celeritas::optical::OnlyReflectionExecutor
.. doxygenclass:: celeritas::optical::TrivialInteractor
.. doxygenclass:: celeritas::optical::LookupTableInteractor
.. doxygenclass:: celeritas::optical::LookupTableInteractionModel

.. _surface_boundary_post:

Boundary crossing
-----------------

If a track exits the surface (i.e., in the initial and final layer, heading
away from the surface), the geometry state is updated accordingly at the end of
the loop.
