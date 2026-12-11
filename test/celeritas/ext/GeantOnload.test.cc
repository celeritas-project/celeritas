//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantOnload.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/GeantOnload.hh"

#include <memory>
#include <string>
#include <vector>
#include <G4ParticleDefinition.hh>

#include "corecel/Config.hh"

#include "corecel/data/AuxParamsRegistry.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "corecel/sys/Device.hh"
#include "geocel/UnitUtils.hh"
#include "celeritas/SimpleCmsTestBase.hh"
#include "celeritas/ext/detail/OnloadProcessor.hh"
#include "celeritas/global/ActionSequence.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/Stepper.hh"
#include "celeritas/phys/PDGNumber.hh"
#include "celeritas/phys/ParticleParams.hh"
#include "celeritas/phys/Primary.hh"
#include "celeritas/user/detail/OnloadParams.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
class GeantOnloadTest : public SimpleCmsTestBase
{
  protected:
    using SPOnload = std::shared_ptr<GeantOnload>;

    //! Create the onload interface with a single stream
    SPOnload make_onload(bool make_processor = true)
    {
        CELER_EXPECT(!processor_);
        auto result = std::make_shared<GeantOnload>(*this->particle(), 1);
        if (make_processor)
        {
            processor_ = result->make_local_processor(StreamId{0});
            EXPECT_TRUE(processor_);
        }
        return result;
    }

    //! Get the names of mapped Geant4 particles
    std::vector<std::string> particle_names(
        GeantOnload::VecParticle const& particles) const
    {
        std::vector<std::string> result;
        for (auto* par : particles)
        {
            CELER_ASSERT(par);
            result.push_back(par->GetParticleName());
        }
        return result;
    }

    //! Get the onload aux params registered with the core params
    std::shared_ptr<detail::OnloadParams const> onload_params() const
    {
        auto const& aux_reg = *this->core()->aux_reg();
        auto aux_id = aux_reg.find("onload-steps");
        CELER_ASSERT(aux_id);
        return std::dynamic_pointer_cast<detail::OnloadParams const>(
            aux_reg.at(aux_id));
    }

    template<MemSpace M>
    void test_step_lifecycle();

  protected:
    GeantOnload::SPProcessor processor_;
};

//---------------------------------------------------------------------------//
/*!
 * Exercise the stepper, onload gather action, and onload processor together.
 *
 * No process in this MR sets \c TrackStatus::onloaded , so no step should be
 * onloaded: this checks that the action and processor are correctly wired
 * into the stepping loop and that the transfer state machine cycles cleanly.
 */
template<MemSpace M>
void GeantOnloadTest::test_step_lifecycle()
{
    auto onload = this->make_onload();
    onload->make_onload_action(*this->core());

    StepperInput input;
    input.params = this->core();
    input.stream_id = StreamId{0};
    input.num_track_slots = 16;
    input.actions = std::make_shared<ActionSequence>(
        *this->action_reg(), ActionSequence::Options{});
    if constexpr (M == MemSpace::device)
    {
        // Core state construction already uses the assigned device stream
        device().create_streams(1);
    }
    Stepper<M> step(input);
    if constexpr (M == MemSpace::device)
    {
        // Allocate the pinned onload output before stepping
        processor_->reserve(this->onload_params()->state_ref<MemSpace::device>(
            step.state().aux()));
    }

    // Warmup must not leave any pending steps
    step.warm_up();
    EXPECT_FALSE(step.has_outstanding_result());
    EXPECT_FALSE(processor_->has_pending_steps());
    EXPECT_EQ(0, processor_->exchange_steps());

    auto complete_step = [&] {
        step.wait();
        EXPECT_TRUE(step.ready());
        EXPECT_EQ(M == MemSpace::device, processor_->has_pending_steps());
        auto result = step.get();

        processor_->copy_pending_steps();
        processor_->process_copied_steps();
        EXPECT_FALSE(processor_->has_pending_steps());
        EXPECT_EQ(0, processor_->exchange_steps());
        return result;
    };

    // Empty step
    step.async();
    EXPECT_FALSE(complete_step());

    Primary primary;
    primary.particle_id = this->particle()->find(pdg::electron());
    ASSERT_TRUE(primary.particle_id);
    primary.energy = units::MevEnergy{10};
    primary.position = from_cm(Real3{0, 150, 10});
    primary.direction = {0, 0, 1};
    primary.event_id = EventId{0};
    primary.primary_id = PrimaryId{0};

    step.async({&primary, 1});
    auto result = complete_step();
    EXPECT_EQ(1, result.generated);
    EXPECT_EQ(0, result.onloaded);
    for (int num_steps = 0; result; ++num_steps)
    {
        ASSERT_LT(num_steps, 512);
        step.async();
        result = complete_step();
        EXPECT_EQ(0, result.onloaded);
    }
}

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//
TEST_F(GeantOnloadTest, construct)
{
    auto onload = this->make_onload();

    // All Celeritas particles are mapped, indexed by particle ID
    auto pnames = this->particle_names(onload->geant_particles());
    static std::string const expected_pnames[] = {"gamma", "e-", "e+"};
    EXPECT_VEC_EQ(expected_pnames, pnames);

    // Track reconstruction is enabled since particles are mapped
    EXPECT_TRUE(processor_->track_reconstruction());
    EXPECT_FALSE(processor_->has_pending_steps());
    EXPECT_EQ(0, processor_->exchange_steps());
}

TEST_F(GeantOnloadTest, make_onload_action)
{
    // Construct core params (and default actions) before counting
    auto const num_aux = this->core()->aux_reg()->size();
    auto const num_actions = this->action_reg()->num_actions();

    auto onload = this->make_onload(/* make_processor = */ false);
    onload->make_onload_action(*this->core());

    // One action and one aux data are registered
    EXPECT_EQ(num_actions + 1, this->action_reg()->num_actions());
    EXPECT_EQ(num_aux + 1, this->core()->aux_reg()->size());
    EXPECT_TRUE(this->action_reg()->find_action("onload-steps"));
    auto params = this->onload_params();
    ASSERT_TRUE(params);
    EXPECT_TRUE(params->host_ref().gamma_nuclear);
    EXPECT_TRUE(params->host_ref().electro_nuclear);

    // The action shares ownership of the onload interface
    EXPECT_EQ(2, onload.use_count());
}

TEST_F(GeantOnloadTest, recreate_local_processor)
{
    auto onload = this->make_onload();
    std::weak_ptr<GeantOnload::OnloadProcessor> previous = processor_;

    // A second call returns the same live processor
    auto duplicate = onload->make_local_processor(StreamId{0});
    EXPECT_EQ(processor_, duplicate);

    processor_.reset();
    EXPECT_FALSE(previous.expired());
    duplicate.reset();
    EXPECT_TRUE(previous.expired());

    // Releasing the processor clears the slot so it can be recreated
    processor_ = onload->make_local_processor(StreamId{0});
    EXPECT_TRUE(processor_);
    EXPECT_EQ(processor_, onload->make_local_processor(StreamId{0}));
}

TEST_F(GeantOnloadTest, step_lifecycle_host)
{
    this->test_step_lifecycle<MemSpace::host>();
}

TEST_F(GeantOnloadTest, TEST_IF_CELER_DEVICE(step_lifecycle_device))
{
    this->test_step_lifecycle<MemSpace::device>();
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
