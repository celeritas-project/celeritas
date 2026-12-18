//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/GenericGeoTestInterface.cc
//---------------------------------------------------------------------------//
#include "GenericGeoTestInterface.hh"

#include <memory>
#include <string>
#include <variant>
#include <gtest/gtest.h>

#include "corecel/Assert.hh"
#include "corecel/Types.hh"
#include "corecel/cont/VariantUtils.hh"
#include "corecel/io/Logger.hh"
#include "corecel/math/ArrayOperators.hh"
#include "corecel/math/ArrayUtils.hh"
#include "corecel/math/SoftEqual.hh"
#include "geocel/CheckedGeoTrackView.hh"
#include "geocel/GeoInterface.hh"
#include "geocel/Types.hh"
#include "geocel/VolumeParams.hh"  // IWYU pragma: keep
#include "geocel/inp/Model.hh"

#include "AncestorExitTester.hh"
#include "GenericGeoResults.hh"
#include "PersistentSP.hh"
#include "TestMacros.hh"

namespace celeritas
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//

//! Try/catch a geometry call during tracking
#define GGTI_TRY_GEO_ACTION(GEO, ACTION) \
    try \
    { \
        ACTION; \
    } \
    catch (CheckedGeoError const& e) \
    { \
        log_ggti_exception(CELER_CODE_PROVENANCE, #ACTION, e); \
        throw GeoTestException{}; \
    } \
    catch (std::exception const& e) \
    { \
        log_ggti_exception(CELER_CODE_PROVENANCE, #ACTION, e, GEO); \
        throw GeoTestException{}; \
    }

//---------------------------------------------------------------------------//

//! Log a detailed CheckedGeoError
void log_ggti_exception(
    LogProvenance where, char const* action, CheckedGeoError const& e)
{
    auto& log = self_logger();
    auto const& d = e.details();
    auto debug_msg = log({d.file, d.line}, LogLevel::error);
    debug_msg << "Failed ";
    if (!d.condition.empty())
    {
        debug_msg << '\'' << d.condition << "' ";
    }
    debug_msg << "at " << d.file << ':' << d.line;

    // Log error message from originating call in `track`
    ADD_FAILURE_AT(std::string{where.file}.c_str(), where.line)
        << "in '" << action << ": " << d.what;
}

//! Log a std exception
void log_ggti_exception(LogProvenance where,
                        char const* action,
                        std::exception const& e,
                        CheckedGeoTrackView const& geo)
{
    auto& log = self_logger();
    // Log error message from originating call in `track`
    log(LogProvenance{where}, LogLevel::error);
    ADD_FAILURE_AT(std::string{where.file}.c_str(), where.line)
        << "in '" << action << "' with geo state " << geo << ": " << e.what();
}

//! Sentinel exception to indicate the caller should fail and return early
class GeoTestException
{
};

//---------------------------------------------------------------------------//
//! Implementation for \c GenericGeoTestInterface::trace : do one step
class TracePropagator
{
  public:
    TracePropagator(GenericGeoTestInterface const& interface,
                    GenericGeoTrackingTolerance const& tol,
                    VolumeParams const& vols)
        : tol_(tol)
        , vols_(vols)
        , unit_length_(interface.unit_length())
        , soft_zero_distance_(tol_.distance)
        , soft_zero_safety_(tol_.safety)
    {
        CELER_EXPECT(tol_.distance > 0);
        CELER_EXPECT(tol_.safety > 0);
        auto&& bbox = interface.geometry_interface()->bbox();
        max_distance_ = distance(bbox.lower(), bbox.upper());
        has_vol_inst_ = !vols_.volume_instance_labels().empty();
    }

    // Propagate the track through one geometry region or boundary.
    void operator()(CheckedGeoTrackView& geo, GenericGeoTrackingResult& result);

  private:
    Propagation move_halfway(CheckedGeoTrackView& geo,
                             GenericGeoTrackingResult& result,
                             real_type distance) const;
    Propagation check_reinitialization(CheckedGeoTrackView& geo,
                                       GenericGeoTrackingResult& result,
                                       real_type half_distance) const;
    std::string volume(CheckedGeoTrackView const& geo) const
    {
        return celeritas::volume_name(geo, vols_);
    }

    GenericGeoTrackingTolerance tol_;
    VolumeParams const& vols_;
    UnitLength unit_length_;
    real_type max_distance_{};
    bool has_vol_inst_{};
    SoftZero<real_type> soft_zero_distance_;
    SoftZero<real_type> soft_zero_safety_;
};

//! Propagate geo through one volume, recording into result
void TracePropagator::operator()(CheckedGeoTrackView& geo,
                                 GenericGeoTrackingResult& result)
{
    // Find next distance
    Propagation next;
    GGTI_TRY_GEO_ACTION(geo, next = geo.find_next_step(max_distance_));

    if (soft_zero_distance_(next.distance))
    {
        result.bumps.push_back(geo.pos() / unit_length_.value);
    }
    else
    {
        next = this->move_halfway(geo, result, next.distance);
    }

    if (next.boundary)
    {
        // Move to the boundary and attempt to cross
        GGTI_TRY_GEO_ACTION(geo, geo.move_to_boundary());
        GGTI_TRY_GEO_ACTION(geo, geo.cross_boundary());
        if (geo.check_normal() && !geo.is_outside())
        {
            Real3 normal{};
            GGTI_TRY_GEO_ACTION(geo, normal = geo.normal());
            // Add post-crossing (interior surface) dot product
            result.dot_normal.push_back(
                std::fabs(dot_product(geo.dir(), normal)));
        }
    }
    else if (next.looping)
    {
        ADD_FAILURE() << "Geo should never return looping flag";
        throw GeoTestException{};
    }
}

//! Move halfway to boundary, re-find, and continue
Propagation TracePropagator::move_halfway(CheckedGeoTrackView& geo,
                                          GenericGeoTrackingResult& result,
                                          real_type distance) const
{
    result.distances.push_back(distance / unit_length_.value);
    result.volumes.emplace_back(this->volume(geo));
    if (has_vol_inst_)
    {
        result.volume_instances.emplace_back(
            celeritas::volume_instance_name(geo, vols_));
    }

    real_type const half_distance = distance / 2;
    GGTI_TRY_GEO_ACTION(geo, geo.move_internal(half_distance));
    Propagation next;
    GGTI_TRY_GEO_ACTION(geo, next = geo.find_next_step(max_distance_));
    EXPECT_SOFT_NEAR(next.distance, half_distance, tol_.distance) << geo;

    real_type safety{0};
    GGTI_TRY_GEO_ACTION(geo, safety = geo.find_safety());
    result.halfway_safeties.push_back(safety / unit_length_.value);

    if (!soft_zero_safety_(safety))
    {
        next = this->check_reinitialization(geo, result, half_distance);
    }
    return next;
}

//! When not on a boundary at a half-step, re-initialize and check consistency
Propagation TracePropagator::check_reinitialization(
    CheckedGeoTrackView& geo,
    GenericGeoTrackingResult& result,
    real_type half_distance) const
{
    GeoTrackInitializer const init{geo.pos(), geo.dir()};
    auto prev_id = geo.impl_volume_id();
    GGTI_TRY_GEO_ACTION(geo, geo = init);
    if (geo.impl_volume_id() != prev_id)
    {
        ADD_FAILURE() << "reinitialization changed the volume from "
                      << result.volumes.back() << " to " << this->volume(geo)
                      << " (alleged safety: " << result.halfway_safeties.back()
                      << " [" << unit_length_.label << "]) ";
        result.volumes.back() += "/" + this->volume(geo);
    }
    Propagation next;
    GGTI_TRY_GEO_ACTION(geo, next = geo.find_next_step(max_distance_));
    real_type length_scale = half_distance;
    for (auto x : geo.pos())
    {
        length_scale = max(length_scale, std::fabs(x));
    }
    EXPECT_NEAR(next.distance, half_distance, tol_.distance * length_scale)
        << "reinitialized distance mismatch (length scale=" << length_scale
        << ") at index " << result.volumes.size() - 1 << ": " << geo;
    return next;
}

}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Track until exiting the geometry.
 *
 * The position uses the length scale defined by the test. It is loop checked
 * using an input value.
 */
auto GenericGeoTestInterface::track(Real3 const& pos,
                                    Real3 const& dir,
                                    TrackingTol const& tol,
                                    int remaining_steps) -> TrackingResult
{
    TrackingResult result;
    CheckedGeoTrackView geo = this->make_checked_track_view();
    CELER_ASSERT(geo);
    if (!geo.check_normal())
    {
        static int warn_count{0};
        world_logger()(CELER_CODE_PROVENANCE,
                       warn_count++ == 0 ? LogLevel::warning : LogLevel::debug)
            << "Surface normal checking is disabled for "
            << this->gdml_basename() << " using " << this->geometry_type();
        result.disable_surface_normal();
    }

    // Note: position is scaled according to test
    auto init = this->make_initializer(pos, dir);

    try
    {
        // Initialize
        GGTI_TRY_GEO_ACTION(geo, geo = init);

        // Trace until exit, failure, or step limit
        TracePropagator trace{*this, tol, *this->get_test_volumes()};
        while (!geo.is_outside())
        {
            trace(geo, result);

            if (remaining_steps-- == 0)
            {
                ADD_FAILURE() << "maximum steps exceeded: " << geo;
                break;
            }
        }
    }
    catch (GeoTestException const&)
    {
        // Exception logged during action: fail the result and return
        result.fail();
    }

    // Delete dot_normals that are all 1
    result.clear_boring_normals();

    return result;
}

// Track until exiting the geometry (default test tol)
auto GenericGeoTestInterface::track(
    Real3 const& pos_cm, Real3 const& dir, int max_steps) -> TrackingResult
{
    return this->track(pos_cm, dir, this->tracking_tol(), max_steps);
}

//---------------------------------------------------------------------------//
/*!
 * Check exiting and relocating inside every enclosing volume.
 *
 * The test is skipped if the geometry doesn't support it. The tolerance is in
 * units of the test's length.
 */
void GenericGeoTestInterface::check_ancestor_exit(size_type num_tracks,
                                                  real_type tol)
{
    if (!this->has_ancestor_exit())
    {
        GTEST_SKIP() << "Exiting an enclosing volume is not implemented for "
                     << this->geometry_type();
    }
    AncestorExitTester check{this, {num_tracks, tol}};
    check();
}

//---------------------------------------------------------------------------//
/*!
 * Get the volume instance stack at a position.
 */
auto GenericGeoTestInterface::volume_stack(Real3 const& pos)
    -> VolumeStackResult
{
    VolumeStackResult result;

    CheckedGeoTrackView geo{this->make_geo_track_view_interface()};
    try
    {
        GGTI_TRY_GEO_ACTION(geo,
                            geo = this->make_initializer(pos, Real3{0, 0, 1}));
    }
    catch (GeoTestException const&)
    {
        result.fail();
        return result;
    }

    auto vlev = geo.volume_level();
    if (!vlev)
    {
        return result;
    }
    std::vector<VolumeInstanceId> inst_ids(vlev.get() + 1);
    geo.volume_instance_id(make_span(inst_ids));

    result = VolumeStackResult::from_span(
        this->get_test_volumes()->volume_instance_labels(),
        make_span(inst_ids));

    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Return test suite name by default.
 */
std::string_view GenericGeoTestInterface::gdml_basename() const
{
    auto* ut = ::testing::UnitTest::GetInstance();
    CELER_ASSERT(ut);
    auto* test = ut->current_test_info();
    CELER_VALIDATE(
        test, << "cannot get default GDML filename when run outside test");
    return test->test_suite_name();
}

//---------------------------------------------------------------------------//
/*!
 * Create a track view with runtime error checking.
 */
CheckedGeoTrackView GenericGeoTestInterface::make_checked_track_view()
{
    CheckedGeoTrackView result{
        this->make_geo_track_view_interface(),
        this->get_test_volumes(),
        this->geometry_interface(),
        this->unit_length(),
    };
    result.logger().level(getenv_loglevel("CELER_LOG_GEO", LogLevel::warning));
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Unit length for "track" testing and other results (defaults to cm).
 */
auto GenericGeoTestInterface::unit_length() const -> UnitLength
{
    return {};
}

//---------------------------------------------------------------------------//
size_type GenericGeoTestInterface::num_track_slots() const
{
    return 1;
}

//---------------------------------------------------------------------------//
/*!
 * Get the safety tolerance (defaults to SoftEq tol).
 */
GenericGeoTrackingTolerance GenericGeoTestInterface::tracking_tol() const
{
    GenericGeoTrackingTolerance result;
    result.distance = SoftEqual{}.rel();
    result.normal = celeritas::sqrt_tol<real_type>;
    result.safety = result.distance;
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Construct an initializer with correct scaling/normalization.
 */
GeoTrackInitializer GenericGeoTestInterface::make_initializer(
    Real3 const& pos_unit_length, Real3 const& dir) const
{
    GeoTrackInitializer init{pos_unit_length, make_unit_vector(dir)};
    init.pos *= static_cast<real_type>(this->unit_length().value);
    return init;
}

//---------------------------------------------------------------------------//
std::string GenericGeoTestInterface::volume_name(GeoTrackView const& geo) const
{
    return ::celeritas::volume_name(geo, *this->get_test_volumes());
}

//---------------------------------------------------------------------------//
std::string GenericGeoTestInterface::unique_volume_name(
    GeoTrackView const& geo) const
{
    return ::celeritas::unique_volume_name(geo, *this->get_test_volumes());
}

//---------------------------------------------------------------------------//
auto GenericGeoTestInterface::get_test_volumes() const -> SPConstVolumes const&
{
    volumes_ = this->volumes();
    if (!volumes_)
    {
        // Built without using Geant4 model
        static PersistentSP<VolumeParams const> pv{
            "GenericGeoTestBase volumes"};

        pv.lazy_update(
            std::string{this->gdml_basename()},
            [g = this->geometry_interface()]() {
                auto model_input = g->make_model_input();
                return std::visit(
                    Overload{[](inp::Volumes const& v) {
                                 return std::make_shared<VolumeParams const>(v);
                             },
                             [](std::shared_ptr<VolumeParams const> const& v) {
                                 return v;
                             }},
                    model_input.volumes);
            });
        volumes_ = pv.value();
    }
    CELER_ENSURE(volumes_);
    return volumes_;
}

}  // namespace test
}  // namespace celeritas
