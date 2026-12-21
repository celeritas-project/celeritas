//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantOnloadAction.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/GeantOnloadAction.hh"

#include <memory>
#include <string>
#include <vector>
#include <G4ParticleDefinition.hh>

#include "corecel/Config.hh"

#include "corecel/cont/Range.hh"
#include "corecel/data/AuxParamsRegistry.hh"
#include "corecel/data/AuxStateVec.hh"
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
#include "celeritas/user/ExampleMctruth.hh"
#include "celeritas/user/StepCollector.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
class GeantOnloadActionTest : public SimpleCmsTestBase
{
  protected:
    using SPAction = std::shared_ptr<GeantOnloadAction>;

    //! Get the names of mapped Geant4 particles
    std::vector<std::string> particle_names(
        GeantOnloadAction::VecParticle const& particles) const
    {
        std::vector<std::string> result;
        for (auto* par : particles)
        {
            CELER_ASSERT(par);
            result.push_back(par->GetParticleName());
        }
        return result;
    }

    //! Create a stepper with a single stream
    template<MemSpace M>
    Stepper<M> make_stepper()
    {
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
        return Stepper<M>{std::move(input)};
    }

    template<MemSpace M>
    void test_step_lifecycle();
};

//---------------------------------------------------------------------------//
/*!
 * Exercise the stepper, onload action, and onload processor together.
 *
 * No process in this MR sets an onload status, so no step should be
 * onloaded: this checks that the action and processor are correctly wired
 * into the stepping loop and that the transfer state machine cycles cleanly.
 * On device, the pinned output is reserved when the state is created.
 */
template<MemSpace M>
void GeantOnloadActionTest::test_step_lifecycle()
{
    auto action = GeantOnloadAction::make_and_insert(*this->core());
    auto step = this->make_stepper<M>();
    auto& processor = action->processor(step.state().aux());

    // Gathered step data match the state size
    EXPECT_EQ(16, action->state_ref<M>(step.state().aux()).size());

    // Warmup must not leave any pending steps
    step.warm_up();
    EXPECT_FALSE(step.has_outstanding_result());
    EXPECT_FALSE(processor.has_pending_steps());
    EXPECT_EQ(0, processor.exchange_count());

    auto complete_step = [&] {
        step.wait();
        EXPECT_TRUE(step.ready());
        EXPECT_EQ(M == MemSpace::device, processor.has_pending_steps());
        auto result = step.get();

        processor.copy_pending_steps();
        processor.process_copied_steps();
        EXPECT_FALSE(processor.has_pending_steps());
        EXPECT_EQ(0, processor.exchange_count());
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
TEST(GeantOnloadStatusTest, is_onloaded)
{
    // Onload statuses follow the dying ones so the status never decreases
    static_assert(TrackStatus::killed < TrackStatus::begin_onload_);

    std::vector<std::string> onloaded;
    for (auto i : range(TrackStatus::size_))
    {
        if (is_onloaded(i))
        {
            onloaded.emplace_back(to_cstring(i));
        }
    }
    static char const* const expected_onloaded[]
        = {"onload_interaction", "onload_tracking"};
    EXPECT_VEC_EQ(expected_onloaded, onloaded);

    // Onloaded tracks are still valid: their hits are gathered
    EXPECT_TRUE(is_track_valid(TrackStatus::onload_interaction));
    EXPECT_TRUE(is_track_valid(TrackStatus::onload_tracking));
}

TEST_F(GeantOnloadActionTest, make_and_insert)
{
    // Construct core params (and default actions) before counting
    auto const num_aux = this->core()->aux_reg()->size();
    auto const num_actions = this->action_reg()->num_actions();

    auto action = GeantOnloadAction::make_and_insert(*this->core());
    ASSERT_TRUE(action);

    // The same object is registered as one action and one aux data
    EXPECT_EQ(num_actions + 1, this->action_reg()->num_actions());
    EXPECT_EQ(num_aux + 1, this->core()->aux_reg()->size());
    auto action_id = this->action_reg()->find_action("onload-steps");
    EXPECT_EQ(action->action_id(), action_id);
    auto aux_id = this->core()->aux_reg()->find("onload-steps");
    EXPECT_EQ(action->aux_id(), aux_id);
    EXPECT_EQ(action.get(),
              dynamic_cast<GeantOnloadAction const*>(
                  this->core()->aux_reg()->at(aux_id).get()));

    // All Celeritas particles are mapped, indexed by particle ID
    static std::string const expected_pnames[] = {"gamma", "e-", "e+"};
    EXPECT_VEC_EQ(expected_pnames,
                  this->particle_names(action->geant_particles()));

    EXPECT_TRUE(action->host_ref().gamma_nuclear);
    EXPECT_TRUE(action->host_ref().electro_nuclear);

    // Only the two registries share ownership: no self-reference
    EXPECT_EQ(3, action.use_count());
}

TEST_F(GeantOnloadActionTest, order_after_hits)
{
    // Register the onload action *before* the step collector so that the
    // sequence cannot rely on registration order
    auto action = GeantOnloadAction::make_and_insert(*this->core());
    auto collector = StepCollector::make_and_insert(
        *this->core(), {std::make_shared<ExampleMctruth>()});
    ASSERT_TRUE(collector);

    auto gather = this->action_reg()->find_action("step-gather-post");
    ASSERT_TRUE(gather);
    EXPECT_LT(action->action_id(), gather);

    // Collect the labels of the sorted step actions after the post-step
    ActionSequence seq{*this->action_reg(), ActionSequence::Options{}};
    std::vector<std::string> labels;
    for (auto const& sp : seq.actions().step())
    {
        if (sp->order() >= StepActionOrder::user_post
            && sp->order() < StepActionOrder::end)
        {
            labels.emplace_back(sp->label());
        }
    }
    static char const* const expected_labels[]
        = {"step-gather-post", "onload-steps"};
    EXPECT_VEC_EQ(expected_labels, labels);
}

TEST_F(GeantOnloadActionTest, local_processor)
{
    auto action = GeantOnloadAction::make_and_insert(*this->core());

    // Each state creates and owns its own processor
    auto step = this->make_stepper<MemSpace::host>();
    auto& processor = action->processor(step.state().aux());
    auto* process_steps
        = dynamic_cast<detail::OnloadProcessor const*>(&processor.consumer());
    ASSERT_TRUE(process_steps);
    EXPECT_TRUE(process_steps->track_reconstruction());
    EXPECT_FALSE(processor.has_pending_steps());
    EXPECT_EQ(0, processor.exchange_count());

    auto other = this->make_stepper<MemSpace::host>();
    EXPECT_NE(&processor, &action->processor(other.state().aux()));
}

TEST_F(GeantOnloadActionTest, step_lifecycle_host)
{
    this->test_step_lifecycle<MemSpace::host>();
}

TEST_F(GeantOnloadActionTest, TEST_IF_CELER_DEVICE(step_lifecycle_device))
{
    this->test_step_lifecycle<MemSpace::device>();
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
