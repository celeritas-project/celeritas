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

A table is defined on a uniform grid of :math:`N` bins in the incidence angle
(not its cosine), with bin edges
:math:`\theta_i = i \pi / (2N)` for :math:`i = 0, \dots, N`, spanning zero to a
quarter turn. In the input (``inp::AxisGrid`` in turns) the grid is given by
its two bounds and its number of points :math:`N + 1`. The incidence angle
:math:`\theta` between the photon direction :math:`\mathbf{\Omega}` and the
surface normal selects the bin :math:`i` for which
:math:`\theta_i \le \theta < \theta_{i+1}`, with the last bin also including
:math:`\theta = \pi/2`. Each bin holds two sets of outgoing directions,
:math:`\{\mathbf{\Omega}^R_{i,k}\}` for reflection and
:math:`\{\mathbf{\Omega}^T_{i,k}\}` for transmission, which are samples of
the outgoing distribution. Each direction has a relative weight
:math:`w_{i,k}` (the input ``Direction::weight``), and the tables with equal
weights (such as Davis) draw uniformly. The directions are stored as (azimuth as
a turn, cosine of the polar angle) pairs relative to the surface normal and the
plane of incidence. Reflected directions have a positive cosine and transmitted
directions a negative one. A bin without directions leaves the photon on its
line: reversed on reflection and unchanged on transmission, as Geant4 does
below one degree of incidence.
The angular table has two sections (reflection and transmission) of equally
many blocks. A block holds the outgoing directions, as (azimuth, polar angle)
pairs, for one incidence angle of one degree, and the reflectivity table has
one value per degree. As in Geant4's ``DielectricLUTDAVIS``, the bin for
incidence angle :math:`\lfloor\theta\rfloor = i \ge 1` degrees draws its
reflected directions from block :math:`i - 1` of the reflection section and its
transmitted directions from block :math:`i` of the transmission section.
Bin zero has no directions. Padding pairs (0, 0) are dropped, as are
transmitted pairs that do not point below the surface. Each pair is stored as
the azimuth in turns and the cosine of the polar angle. The number of bins, the
number of pairs per block and the number of blocks are taken from the data.

The reflectivity of the table is imported as a ``DavisGridReflection`` and the
directions as a ``SurfaceLookupTable`` (see :ref:`optical_lookup_table_model`).
Geant4 reads the reflectivity at the truncated incidence angle in degrees
without interpolation, so the 90 values are constant in 90 bins with 91 edges.
A Davis surface with a ``REFLECTIVITY``, ``TRANSMITTANCE`` or ``EFFICIENCY``
property is rejected, because the model takes reflectivity and transmission
from its table and does not model efficiency.

The interaction model samples the outgoing direction from the table, after the
reflectivity step has chosen between reflection and transmission. For
incidence in bin :math:`i` the surface kernel is

.. math::

   p_s(\mathbf{\Omega} \to \mathbf{\Omega}', \lambda \to \lambda')
   = \delta(\lambda' - \lambda) \left[
     R_i \, f^R_i(\mathbf{\Omega}')
     + (1 - R_i) \, f^T_i(\mathbf{\Omega}')
   \right],
   \qquad
   f^X_i(\mathbf{\Omega}') = \sum_{k=1}^{N^X_i}
     \frac{w^X_{i,k}}{\sum_j w^X_{i,j}}
     \delta(\mathbf{\Omega}' - \mathbf{\Omega}^X_{i,k}) \,,

where :math:`R_i` is, for Davis surfaces, the reflectivity of the ``DavisGridReflection``. A photon
for which the reflectivity step returns ``interact`` is reflected into a
direction of the reflection table, and a photon for which it returns
``refract`` is transmitted into a direction of the transmission table. A table
with no transmitted directions absorbs a refracted photon. The tables do not
depend on the wavelength, the kernel has no separate refraction term (the
transmitted directions already include refraction by the rough surface), and
the refractive indices of the adjacent materials are not used: the tables are
valid for the material pair they were computed for.

The LBNL tables (type ``dielectric_LUT`` with model ``LUT``) are imported into
the same input. Geant4 provides one table for each of the 21 finishes from
``polishedlumirrorair`` to ``groundvm2000glue`` except ``polishedair``,
``etchedair`` and ``groundair`` (which have no file), as a value for each
whole degree of incidence :math:`a = 0, \dots, 90`, polar index :math:`t` and
azimuthal index :math:`p`, with angles
:math:`\theta = -90 + 4 t` and :math:`\phi = -90 + 5 p` degrees. The import
creates 91 bins centered on whole degrees (edges at half degrees below zero and
above a quarter turn, so that the bin is the incidence angle rounded to a whole
degree, as in Geant4), each with the table value as weight of each direction. Geant4 starts from the reversed photon direction,
rotates it in the plane of incidence by (incidence angle :math:`- \theta`),
then by :math:`-\phi` about the axis perpendicular to it and to the plane
normal; in the frame of the interaction (azimuth :math:`\alpha` from the
forward in-plane direction, polar angle :math:`\epsilon` from the normal) the
result is

.. math::

   \cos\epsilon = \cos\phi \cos\theta, \quad
   \sin\epsilon \cos\alpha = -\cos\phi \sin\theta, \quad
   \sin\epsilon \sin\alpha = \sin\phi \,.

The surface's ``REFLECTIVITY`` and ``TRANSMITTANCE`` properties (default one
and zero) and ``EFFICIENCY`` decide between reflection, transmission and
absorption, as in the grid reflectivity model, before the table gives the
direction of a reflected photon; a transmitted photon crosses the surface
unchanged, as in Geant4. Differences from Geant4 11.4.3: Geant4 draws
the last polar and azimuthal index never (Geant4 bug report 2817), and the
import omits these cells too. A direction with :math:`\theta = -90` or
:math:`\phi = -90` degrees is tangent to the surface. Geant4 repeats the whole
sampling (including the choice between reflection and absorption) only if its
rounded direction does not point away from the surface. Nearly all of these
directions have a tiny positive component along the normal
(:math:`\cos(-\pi/2)` is positive in double precision), so Geant4 keeps them
and they leave along the tangent. The import omits these cells, so the
probability of reflection for :math:`R < 1` is :math:`R`; it differs from
Geant4's only by the fraction of tangent draws that Geant4 repeats, which is
at most :math:`R (1 - q) / (1 - R q)` for the fraction :math:`q` of the table
weight that is omitted (up to 0.70 at grazing incidence). At
normal incidence the azimuth is measured from an arbitrary in-plane direction,
and an incidence angle exactly half way between two whole degrees goes to the
upper bin (Geant4 rounds it to an even degree).

.. table:: Mapping of Davis and LBNL surfaces to Celeritas inputs (in the ``celeritas::inp`` namespace).

   +----------------------------------------+-------------------------------------------------------------+
   | Geant4                                 | Celeritas                                                   |
   +========================================+=============================================================+
   | ``dielectric_LUTDAVIS`` type           | :code:`DavisGridReflection` (reflectivity) and              |
   |                                        | :code:`LookupTableInteraction` (outgoing directions), on a  |
   |                                        | polished surface                                            |
   +----------------------------------------+-------------------------------------------------------------+
   | ``*_LUT`` finish                       | :code:`LookupTableInteraction::table`: one shared           |
   |                                        | :code:`SurfaceLookupTable` per finish                       |
   +----------------------------------------+-------------------------------------------------------------+
   | ``dielectric_LUT`` type,               | :code:`LookupTableInteraction` (polished) with              |
   | ``LUT`` model                          | :code:`GridReflection` from ``REFLECTIVITY``,               |
   |                                        | ``TRANSMITTANCE``, ``EFFICIENCY``                           |
   +----------------------------------------+-------------------------------------------------------------+
