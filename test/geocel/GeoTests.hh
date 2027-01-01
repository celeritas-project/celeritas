//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/GeoTests.hh
//---------------------------------------------------------------------------//
#pragma once

#include <string_view>

#include "geocel/Types.hh"

#include "GenericGeoResults.hh"
#include "TestMacros.hh"
#include "UnitUtils.hh"

namespace celeritas
{
class CheckedGeoTrackView;

namespace test
{
class GenericGeoTestInterface;

//---------------------------------------------------------------------------//
/*!
 * Test the ATLAS HGTD (translated distant pancakes).
 */
class AtlasHgtdGeoTest
{
  public:
    static std::string_view gdml_basename() { return "atlas-hgtd"; }

    //! Construct with a reference to the GoogleTest
    AtlasHgtdGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;
    void test_volume_stack() const;
    void test_detailed_tracking() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the CMS EE (reflecting) geometry.
 */
class CmsEeBackDeeGeoTest
{
  public:
    static std::string_view gdml_basename() { return "cms-ee-back-dee"; }

    //! Construct with a reference to the GoogleTest
    CmsEeBackDeeGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_accessors() const;
    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the CMS polycone geometry.
 */
class CmseGeoTest
{
  public:
    static std::string_view gdml_basename() { return "cmse"; }

    //! Construct with a reference to the GoogleTest
    CmseGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;
    void test_reentrant_bump() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the four-levels geometry.
 */
class DuneCryostatGeoTest
{
  public:
    static std::string_view gdml_basename() { return "dune-cryostat"; }

    //! Construct with a reference to the GoogleTest
    DuneCryostatGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_locate_point() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the four-levels geometry.
 */
class FourLevelsGeoTest
{
  public:
    static std::string_view gdml_basename() { return "four-levels"; }

    //! Construct with a reference to the GoogleTest
    FourLevelsGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_accessors() const;
    void test_consecutive_compute() const;
    void test_detailed_tracking() const;
    void test_reentrant() const;
    void test_reentrant_normal() const;
    void test_locate_point() const;
    void test_pico_step() const;
    void test_safety() const;
    void test_small_steps() const;
    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the LAr sphere.
 */
class LarSphereGeoTest
{
  public:
    static std::string_view gdml_basename() { return "lar-sphere"; }

    //! Construct with a reference to the GoogleTest
    LarSphereGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;
    void test_trace_coincident() const;
    void test_volume_stack() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the multi-level geometry.
 */
class MultiLevelGeoTest
{
  public:
    using R2 = Array<real_type, 2>;
    using VecR2 = std::vector<R2>;

    static std::string_view gdml_basename() { return "multi-level"; }
    static VecR2 get_test_points();

    //! Construct with a reference to the GoogleTest
    MultiLevelGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;
    void test_unique_instance() const;
    void test_volume_level() const;
    void test_volume_stack() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the optical surfaces geometry.
 */
class OpticalSurfacesGeoTest
{
  public:
    static std::string_view gdml_basename() { return "optical-surfaces"; }

    //! Construct with a reference to the GoogleTest
    OpticalSurfacesGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test}
    {
    }

    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test a bunch of polyhedra.
 */
class PolyhedraGeoTest
{
  public:
    static std::string_view gdml_basename() { return "polyhedra"; }

    //! Construct with a reference to the GoogleTest
    PolyhedraGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the B5 (replica) geometry.
 */
class ReplicaGeoTest
{
  public:
    static std::string_view gdml_basename() { return "replica"; }

    //! Construct with a reference to the GoogleTest
    ReplicaGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;
    void test_volume_stack() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the simple CMS geometry.
 */
class SimpleCmsGeoTest
{
  public:
    static std::string_view gdml_basename() { return "simple-cms"; }

    //! Construct with a reference to the GoogleTest
    SimpleCmsGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;
    void test_detailed_tracking() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the solids geometry.
 */
class SolidsGeoTest
{
  public:
    static std::string_view gdml_basename() { return "solids"; }

    //! Construct with a reference to the GoogleTest
    SolidsGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_accessors() const;
    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test TestEm3 (nested structures).
 */
class TestEm3GeoTest
{
  public:
    static std::string_view gdml_basename() { return "testem3"; }

    //! Construct with a reference to the GoogleTest
    TestEm3GeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test TestEm3 (flattened).
 */
class TestEm3FlatGeoTest
{
  public:
    static std::string_view gdml_basename() { return "testem3-flat"; }

    //! Construct with a reference to the GoogleTest
    TestEm3FlatGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test tilecal plug.
 */
class TilecalPlugGeoTest
{
  public:
    static std::string_view gdml_basename() { return "tilecal-plug"; }

    //! Construct with a reference to the GoogleTest
    TilecalPlugGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test two boxes separated by a gap (1e-9 cm) comparable to the surface
 * tolerance.
 */
class TinyGapGeoTest
{
  public:
    static std::string_view gdml_basename() { return "tiny-gap"; }

    //! Construct with a reference to the GoogleTest
    TinyGapGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_reflect_after_push() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the transformed box geometry.
 */
class TransformedBoxGeoTest
{
  public:
    static std::string_view gdml_basename() { return "transformed-box"; }

    //! Construct with a reference to the GoogleTest
    TransformedBoxGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test}
    {
    }

    void test_accessors() const;
    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
/*!
 * Test the two-box geometry.
 *
 * Inner box \c inner enclosed in an outer box \c world . The box's half-width
 * is 5 cm.
 */
class TwoBoxesGeoTest
{
  public:
    static std::string_view gdml_basename() { return "two-boxes"; }

    //! Construct with a reference to the GoogleTest
    TwoBoxesGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_accessors() const;
    void test_detailed_tracking() const;
    void test_reentrant() const;
    void test_reentrant_undo() const;
    void test_substep_retry() const;
    void test_substep_retry_backscatter() const;
    void test_tangent() const;
    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;

    CheckedGeoTrackView approach_with_substeps() const;
};

//---------------------------------------------------------------------------//
/*!
 * Test the ALICE ZDC (parameterised) geometry.
 */
class ZnenvGeoTest
{
  public:
    static std::string_view gdml_basename() { return "znenv"; }

    //! Construct with a reference to the GoogleTest
    ZnenvGeoTest(GenericGeoTestInterface* geo_test) : test_{geo_test} {}

    void test_trace() const;

  private:
    GenericGeoTestInterface* test_;
};

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
