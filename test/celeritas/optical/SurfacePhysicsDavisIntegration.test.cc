//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfacePhysicsDavisIntegration.test.cc
//---------------------------------------------------------------------------//
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "corecel/cont/Range.hh"
#include "corecel/cont/Span.hh"
#include "corecel/math/Turn.hh"
#include "corecel/sys/Environment.hh"
#include "geocel/UnitUtils.hh"
#include "celeritas/geo/CoreGeoParams.hh"
#include "celeritas/io/ImportData.hh"
#include "celeritas/optical/TrackInitializer.hh"

#include "SurfacePhysicsIntegrationTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{
namespace test
{
using ::celeritas::test::from_cm;
//---------------------------------------------------------------------------//
//! Count the photons that left a surface on each side of it
struct CountSides
{
    size_type num_reflected{0};
    size_type num_transmitted{0};
    size_type num_absorbed{0};

    //! Score a photon that hit the +y face of a box
    void operator()(CoreTrackView const& track)
    {
        if (track.sim().status() == TrackStatus::killed)
        {
            ++num_absorbed;
        }
        else if (track.geometry().dir()[1] < 0)
        {
            ++num_reflected;
        }
        else
        {
            ++num_transmitted;
        }
    }
};

//---------------------------------------------------------------------------//
/*!
 * Transport photons through Davis surfaces imported from Geant4.
 *
 * The geometry has water boxes with a polished and a detector Davis surface.
 * The test needs the Geant4 RealSurface data (see
 * \c DavisSurfaceImporterTest ). The expected reflected fractions are the
 * values in the \c Polished_LUTR and \c Detector_LUTR files of RealSurface
 * 2.2.
 */
class SurfacePhysicsDavisIntegrationTest
    : public SurfacePhysicsIntegrationTestBase
{
  public:
    static constexpr size_type num_photons = 10000;

    std::string_view gdml_basename() const override { return "optical-davis"; }

    void SetUp() override
    {
#if CELERITAS_GEANT4_VERSION < 0x0a0702
        GTEST_SKIP() << "The GDML reader of Geant4 before 10.7.2 does not "
                        "know the Davis model";
#endif
        std::string const dir = celeritas::getenv("G4REALSURFACEDATA");
        if (!std::filesystem::is_directory(dir))
        {
            GTEST_SKIP() << "Geant4 RealSurface data is not available "
                            "(G4REALSURFACEDATA)";
        }
    }

    SPConstOpticalSurfacePhysics build_optical_surface_physics() override
    {
        return std::make_shared<SurfacePhysicsParams>(
            this->optical_action_reg().get(),
            this->imported_data().optical_physics.surfaces);
    }

    //! The surface models are imported
    void setup_surface_models(inp::OpticalSurfacePhysics&) const final {}

    //! Shoot photons from inside a box at its +y face
    CountSides run_box(std::string const& volume, double x_cm, Turn angle)
    {
        auto const volume_id
            = this->geometry()->impl_volumes().find_unique(volume);
        CELER_VALIDATE(volume_id, << "no volume " << volume);

        real_type sin_theta;
        real_type cos_theta;
        sincos(angle, &sin_theta, &cos_theta);
        std::vector<TrackInitializer> inits(
            num_photons,
            TrackInitializer{units::MevEnergy{3e-6},
                             from_cm(Real3{static_cast<real_type>(x_cm),
                                           static_cast<real_type>(0.4),
                                           0}),
                             Real3{sin_theta, cos_theta, 0},  // direction
                             Real3{0, 0, 1},  // polarization
                             0,  // time
                             {},  // primary
                             volume_id});

        count_ = {};
        generate_->insert(*state_, make_span(inits));
        (*transport_)(*state_);
        return count_;
    }

  protected:
    CountSides count_;
};

//---------------------------------------------------------------------------//
TEST_F(SurfacePhysicsDavisIntegrationTest, reflected_fraction)
{
    this->create_collector(count_);
    this->initialize_run();

    struct Case
    {
        char const* volume;
        double x_cm;  //!< center of the box
        Turn angle;  //!< incidence angle
        double reflectivity;  //!< value of the data file for the bin
    };
    constexpr real_type degree = real_type(1) / 360;
    for (Case const& c : {
             Case{"polished_b_box", 0, Turn{0.5 * degree}, 0.087875},
             Case{"polished_b_box", 0, Turn{30.5 * degree}, 0.175650},
             Case{"polished_b_box", 0, Turn{45.5 * degree}, 1.0},
             Case{"detector_box", 3, Turn{30.5 * degree}, 0.009574},
         })
    {
        SCOPED_TRACE(std::string{c.volume} + " at "
                     + std::to_string(c.angle.value()) + " turns");
        auto const count = this->run_box(c.volume, c.x_cm, c.angle);

        // Binomial counts: four standard deviations
        double const mean = c.reflectivity * num_photons;
        double const tol = 4 * std::sqrt(mean * (1 - c.reflectivity));
        EXPECT_NEAR(mean, static_cast<double>(count.num_reflected), tol);

        // The detector finish has no transmission data
        bool const detector = std::string{c.volume} == "detector_box";
        EXPECT_EQ(num_photons - count.num_reflected,
                  detector ? count.num_absorbed : count.num_transmitted);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
