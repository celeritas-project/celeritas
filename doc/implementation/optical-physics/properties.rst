.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. _optical_properties:

Optical properties
==================

Each "physics material" (i.e., a combination of material and physics options) can
have an associated "optical material" (compatible with optical photons).

.. doxygenclass:: celeritas::optical::MaterialParams

Users can define "boundary" and "interface" surfaces representing,
respectively, the entire boundary of a volume (all points where it touches the
parent or child volumes) and the common face between two adjacent volume
instances.  See :ref:`api_geometry` for a discussion of these definitions and
:ref:`api_geant4_geo` for their translation from Geant4.

Bulk properties
---------------

When importing from Geant4, each optical material corresponds to a single
:cpp:class:`G4MaterialPropertiesTable` that has a ``RINDEX`` material property.
(It also provides a special case for water if no material table is associated,
allowing Rayleigh scattering by default by providing an isothermal
compressibility and assuming STP.)

Celeritas translates many Geant4 material properties into its internal physics
input parameters. It also allows material-specific user configuration of
Celeritas-only physics, using properties listed in the following table.

.. table:: Celeritas-only properties, with the ``CELER_`` prefix omitted.

   +-------------------------------------+-------------------------------------------------------------+
   | Name                                | Description                                                 |
   +=====================================+=============================================================+
   | :code:`SCINTILLATIONLAMBDAMEAN`     | Mean wavelength of the Gaussian scintillation peak [mm]     |
   +-------------------------------------+-------------------------------------------------------------+
   | :code:`SCINTILLATIONLAMBDASIGMA`    | Standard deviation of the Gaussian scintillation peak [mm]  |
   +-------------------------------------+-------------------------------------------------------------+

Surface properties
------------------

Geant4 surfaces may be configured with the following variables:

.. table:: Geant4 surface parameters.

    +--------+------------------------------------------------------------------+
    | Name   | Description                                                      |
    +========+==================================================================+
    | model  | Model used for optical surface physics                           |
    +--------+------------------------------------------------------------------+
    | finish | Level of a surface's roughness                                   |
    +--------+------------------------------------------------------------------+
    | type   | Type of optical materials on either side of the surface          |
    +--------+------------------------------------------------------------------+
    | value  | Used by the surface finish to parameterize the surface roughness |
    +--------+------------------------------------------------------------------+

.. table:: Model independent surface properties.

    +-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
    | Name                  | Description                                                                                                                               |
    +=======================+===========================================================================================================================================+
    | :code:`REFLECTIVITY`  | One minus the probability the photon is absorbed on the surface.                                                                          |
    +-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
    | :code:`TRANSMITTANCE` | Probability the photon is transmitted across the surface without change.                                                                  |
    +-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
    | :code:`EFFICIENCY`    | Quantum efficiency of the detector attached to the surface. If a photon is absorbed, this is the probability it is subsequently detected. |
    +-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+

In the grid reflectivity model, ``EFFICIENCY`` makes an absorbed photon
transmitted with that probability; Geant4 absorbs the photon and records its
detection.

.. _optical_glisur_model:

GLISUR Model
^^^^^^^^^^^^

Geant3's default model, referred to as ``GLISUR``, supports a uniform smear
roughness for both dielectric-dielectric and dieletric-metal surfaces.

.. table:: Mapping of GLISUR model finishes to Celeritas inputs (in the ``celeritas::inp`` namespace).

    +--------------+----------------------------------------------+-------------------------------------+
    | Finish       | Roughness                                    | Reflection Mode                     |
    +==============+==============================================+=====================================+
    | ``polished`` | No roughness                                 | :code:`ReflectionForm::from_spike`  |
    +--------------+----------------------------------------------+-------------------------------------+
    | ``ground``   | Smear roughness with roughness ``1 - value`` | :code:`ReflectionForm::from_lobe`   |
    +--------------+----------------------------------------------+-------------------------------------+

.. table:: Mapping of GLISUR model types to Celeritas inputs (in the ``celeritas::inp`` namespace).

   +---------------------------+------------------------------------------------+
   | Type                      | Interaction                                    |
   +===========================+================================================+
   | ``dielectric_dielectric`` | :code:`DielectricInteraction::from_dielectric` |
   +---------------------------+------------------------------------------------+
   | ``dielectric_metal``      | :code:`DielectricInteraction::from_metal`      |
   +---------------------------+------------------------------------------------+

.. _optical_unified_model:

UNIFIED Model
^^^^^^^^^^^^^

The UNIFIED model provides a probabilistic set of possible types of reflection
a photon may undergo. These are stores as properties on a surface's property
table, which is loaded into Celeritas as a
:code:`celeritas::inp::ReflectionForm`

.. table:: Description of UNIFIED reflection modes.

    +-------------------------------+--------------------------------------------------------------------------------------------+
    | Name                          | Description                                                                                |
    +===============================+============================================================================================+
    | :code:`SPECULARSPIKECONSTANT` | Probability to reflect with respect to the surface's global normal (no roughness sampling) |
    +-------------------------------+--------------------------------------------------------------------------------------------+
    | :code:`SPECULARLOBECONSTANT`  | Probability to reflect with respect to a facet normal as sampled by the surface roughness  |
    +-------------------------------+--------------------------------------------------------------------------------------------+
    | :code:`BACKSCATTERCONSTANT`   | Probability to directly back-scatter (opposite direction and polarization)                 |
    +-------------------------------+--------------------------------------------------------------------------------------------+

As with the ``GLISUR`` model, the surface type determines the Celeritas
interaction model:

.. table:: Mapping of UNIFIED model types to Celeritas inputs (in the ``celeritas::inp`` namespace).

   +---------------------------+------------------------------------------------+
   | Type                      | Interaction                                    |
   +===========================+================================================+
   | ``dielectric_dielectric`` | :code:`DielectricInteraction::from_dielectric` |
   +---------------------------+------------------------------------------------+
   | ``dielectric_metal``      | :code:`DielectricInteraction::from_metal`      |
   +---------------------------+------------------------------------------------+

Both of which support the ``polished`` and ``ground`` finishes as well:

.. table:: Mapping of UNIFIED model basic finishes to Celeritas inputs (in the ``celeritas::inp`` namespace).

    +--------------+-------------------------------------------------+-----------------------------------------+
    | Finish       | Roughness                                       | Reflection Mode                         |
    +==============+=================================================+=========================================+
    | ``polished`` | No roughness                                    | :code:`ReflectionForm::from_spike`      |
    +--------------+-------------------------------------------------+-----------------------------------------+
    | ``ground``   | Gaussian roughness with ``sigma_alpha = value`` | Populated from UNIFIED reflection modes |
    +--------------+-------------------------------------------------+-----------------------------------------+

The UNIFIED model further supports front-painted and back-painted finishes for
dielectric-dielectric interfaces. A painted surface is entirely reflective with
a fixed reflection mode.

.. table:: Mapping of UNIFIED model dielectric-dielectric front-painted finishes to Celeritas inputs (in the ``celeritas::inp`` namespace).

   +--------------------------+--------------+----------------------------------------+
   | Finish                   | Roughness    | Interaction                            |
   +==========================+==============+========================================+
   | ``polishedfrontpainted`` | No roughness | :code:`ReflectionMode::specular_spike` |
   +--------------------------+--------------+----------------------------------------+
   | ``groundfrontpainted``   | No roughness | :code:`ReflectionMode::diffuse_lobe`   |
   +--------------------------+--------------+----------------------------------------+

Back-painted finishes are used to represent surfaces such as a "crystal - air
gap - wrapping" where there's an interstitial material between the initial
material and the wrapping. The ``RINDEX`` present on a surface material
property table represents the refractive index of the interstitial material when
applying the Fresnel equations between the initial and interstitial materials.
Furthermore, if reflectivity grids are defined on the surface, they only apply
to the initial-interstitial interface and not the painted surface for
back-painted finishes.

Back-painted surfaces are represented as combinations of the above surfaces,
with the interstitial material determined by the ``RINDEX`` of the surface
material property table.

.. table:: Surface construction of UNIFIED model dielectric-dielectric back-painted finishes in Celeritas.

   +-------------------------+--------------------------------------+----------------------------+
   | Finish                  | Initial-Interstitial Surface         | Interstitial-Final Surface |
   +=========================+======================================+============================+
   | ``polishedbackpainted`` | UNIFIED dielectric-dielectric ground | Polished front-painted     |
   +-------------------------+--------------------------------------+----------------------------+
   | ``groundbackpainted``   | UNIFIED dielectric-dielectric ground | Ground front-painted       |
   +-------------------------+--------------------------------------+----------------------------+

.. _optical_davis_properties:

``DAVIS``/``LUTDAVIS``
^^^^^^^^^^^^^^^^^^^^^^^

Geant4 provides tables of reflectivity and outgoing directions through its
Davis look-up table (LUT) model (named after the University of California,
Davis, where it was developed), which uses tables
computed from the measured three-dimensional topography of LYSO crystal
surfaces :cite:`roncali-simulationlight-2013`, with a reflector attached to
the crystal for some finishes :cite:`roncali-integratedmodel-2017`. Geant4
ships the tables in its ``RealSurface`` data, and the finish selects the table
:cite:`stockhoff-advancedoptical-2017`. Since Geant4 10.7 the
``G4OpticalSurface`` constructor reads them only for a surface with model
``DAVIS`` and type ``dielectric_LUTDAVIS`` (older versions read them for that
type with any model). The import requires both: it rejects a surface of that
type with another model, which may have no tables.

The angular table has two sections (reflection and transmission) of equally
many blocks, and the bin for incidence angle :math:`\lfloor\theta\rfloor = i`
degrees draws its reflected and transmitted directions from block
:math:`i + S` of both sections; this differs from Geant4's pairing. The offset
:math:`S` per finish, the evidence and the rules for padding, empty
transmission bins and repeated blocks are in the documentation of
``celeritas::detail::DavisTableBuilder`` (``DavisTableBuilder.hh``), the one
place that gives them. Each pair is stored as the azimuth and the polar angle
in turns.

The reflectivity of the table is imported as a ``DavisGridReflection`` and the
directions as a ``SurfaceLookupTable`` (see :ref:`optical_lookup_table_model`).
Geant4 reads the reflectivity at the truncated incidence angle in degrees
without interpolation, so the values are constant in bins of one degree from
0 to a quarter turn.
A Davis surface with a ``REFLECTIVITY``, ``TRANSMITTANCE`` or ``EFFICIENCY``
property is rejected, because the model takes reflectivity and transmission
from its table and does not model efficiency.

.. _optical_lbnl_properties:

``LUT``
^^^^^^^

Geant4's ``dielectric_LUT`` surface type with the ``LUT`` model uses the
look-up tables of the Lawrence Berkeley National Laboratory (LBNL), which come
from measured surface reflectance :cite:`janecek-simulatingscintillator-2010`.
They are imported into the same input as the Davis tables (see
:ref:`optical_lookup_table_model`), one table per finish. Geant4 provides a
table for each of the 21 finishes from ``polishedlumirrorair`` to
``groundvm2000glue`` except ``polishedair``, ``etchedair`` and ``groundair``
(which have no file). A table has a value for each whole degree of incidence
:math:`a = 0, \dots, 90`, polar index :math:`t` and azimuthal index :math:`p`,
with angles :math:`\theta = -90 + 4 t` and :math:`\phi = -90 + 5 p` degrees.
The numbers of polar and azimuthal indices come from Geant4's accessors. The
import creates 91 bins centered on whole degrees (edges at half degrees below
zero and above a quarter turn, so that the bin is the incidence angle rounded
to a whole degree, as in Geant4), each with the table value as weight of each
direction.

Geant4 starts from the reversed photon direction, rotates it in the plane of
incidence by (incidence angle :math:`- \theta`), then by :math:`-\phi` about the
axis perpendicular to it and to the plane normal; in the frame of the
interaction (azimuth :math:`\alpha` from the forward in-plane direction, polar
angle :math:`\epsilon` from the normal) the result is

.. math::

   \cos\epsilon = \cos\phi \cos\theta, \quad
   \sin\epsilon \cos\alpha = -\cos\phi \sin\theta, \quad
   \sin\epsilon \sin\alpha = \sin\phi \,.

A *cell* is one value of the table: an incidence angle :math:`a`, a polar
index :math:`t` and an azimuthal index :math:`p`.

The surface's ``REFLECTIVITY``, ``TRANSMITTANCE`` and ``EFFICIENCY`` properties
decide between reflection, transmission and absorption, using the grid
reflectivity model, before the table gives the direction of a reflected photon.
In the rest of this section :math:`R` is the ``REFLECTIVITY``, the probability
that a photon is reflected and not transmitted or absorbed. A surface without
any of the three properties reflects every photon (:math:`R = 1`,
transmittance zero), as in Geant4. ``TRANSMITTANCE`` or ``EFFICIENCY`` without
``REFLECTIVITY`` is an error, and ``TRANSMITTANCE`` defaults to zero. A
transmitted photon crosses the surface unchanged, as in Geant4.

Differences from Geant4 11.4.3:

1. Geant4 never draws the last polar and azimuthal index (Geant4 bug report
   2817), and the import omits these cells too.
2. A cell with :math:`\theta = -90` or :math:`\phi = -90` degrees (a *tangent*
   cell) gives a direction tangent to the surface, which is not a reflection
   into the incident medium (the table requires a positive polar cosine). Geant4
   repeats the whole sampling (including the choice between reflection and
   absorption) if the normal component of its rounded direction is not
   positive, and for a tangent cell the sign is set by rounding. The sign
   depends on the incidence angle, not on the azimuth: at an incidence angle
   either Geant4 keeps every tangent draw or repeats every one. The import
   omits the tangent cells, so its probability of reflection is :math:`R`.
   Where Geant4 repeats the tangent draws, its probability of reflection is
   :math:`R (1 - q) / (1 - R q)` for the fraction :math:`q` of the table
   weight that is omitted (:math:`q` reaches 0.70 at grazing incidence), which
   is below :math:`R` by at most 0.29 (at :math:`q = 0.70`,
   :math:`R \approx 0.65`); where Geant4 keeps them, the probabilities agree.
   At normal incidence the azimuth is measured from the polarization, which is
   arbitrary, and an incidence angle
   exactly half way between two whole degrees goes to the upper bin (Geant4
   rounds it to an even degree).

.. _optical_lut_mapping:

Mapping of look-up-table surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Davis (:ref:`optical_davis_properties`) and LBNL
(:ref:`optical_lbnl_properties`) surfaces map to Celeritas inputs as follows.

.. table:: Mapping of Davis and LBNL surfaces to Celeritas inputs (in the ``celeritas::inp`` namespace).

   +----------------------------------------+-------------------------------------------------------------+
   | Geant4                                 | Celeritas                                                   |
   +========================================+=============================================================+
   | ``dielectric_LUTDAVIS`` type           | :code:`DavisGridReflection` (reflectivity) and              |
   |                                        | :code:`LookupTableInteraction` (outgoing directions), on a  |
   |                                        | polished surface                                            |
   +----------------------------------------+-------------------------------------------------------------+
   | ``*_LUT`` finish (Davis),              | :code:`LookupTableInteraction::table`: one shared           |
   | ``polishedlumirrorair`` to             | :code:`SurfaceLookupTable` per finish                       |
   | ``groundvm2000glue`` (LBNL)            |                                                             |
   +----------------------------------------+-------------------------------------------------------------+
   | ``dielectric_LUT`` type,               | :code:`LookupTableInteraction` (polished) with              |
   | ``LUT`` model                          | :code:`GridReflection` from ``REFLECTIVITY``,               |
   |                                        | ``TRANSMITTANCE``, ``EFFICIENCY``                           |
   +----------------------------------------+-------------------------------------------------------------+
