//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/OnloadProcessor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/detail/OnloadProcessor.hh"

#include <memory>
#include <vector>
#include <G4ParticleTable.hh>

#include "corecel/data/Ref.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"
#include "celeritas/SimpleCmsTestBase.hh"
#include "celeritas/phys/PDGNumber.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"

#include "celeritas_test.hh"

using celeritas::units::MevEnergy;

namespace celeritas
{
namespace detail
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//
//! Copy and process pending device steps synchronously
void process_pending(
    StepProcessor<OnloadStepOutput, OnloadStateData>& process_steps)
{
    process_steps.copy_pending_steps();
    process_steps.process_copied_steps();
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
class OnloadProcessorTest : public ::celeritas::test::SimpleCmsTestBase
{
  protected:
    using VecParticle = OnloadProcessor::VecParticle;
    using HostStates = OnloadStateData<Ownership::value, MemSpace::host>;
    using DeviceStates = OnloadStateData<Ownership::value, MemSpace::device>;

    void SetUp() override
    {
        // Onloaded processes are applied only to gammas and electrons
        params_.gamma_nuclear = true;
        params_.electro_nuclear = true;
    }

    VecParticle make_particles()
    {
        // Load particles from Geant4
        this->physics();

        VecParticle result;
        auto& g4particles = *G4ParticleTable::GetParticleTable();
        for (auto p : {pdg::gamma(), pdg::electron(), pdg::positron()})
        {
            result.push_back(g4particles.FindParticle(p.get()));
            CELER_ASSERT(result.back());
        }
        return result;
    }

    //! Mock output of onloaded gamma- and electro-nuclear steps
    OnloadStepOutput make_output() const
    {
        OnloadStepOutput out;
        out.track_id = {TrackId{0}, TrackId{2}, TrackId{4}};
        out.energy = {MevEnergy{10}, MevEnergy{20}, MevEnergy{30}};
        out.time = {1, 2, 3};
        out.pos = {Real3{100, 0, 0}, Real3{0, 150, 10}, Real3{0, 200, -20}};
        out.dir = {Real3{1, 0, 0}, Real3{0, 1, 0}, Real3{0, 0, -1}};
        return out;
    }

    //! Fill host states from the mock output, leaving every other slot empty
    HostStates make_host_states(real_type energy_scale = 1) const
    {
        auto const out = this->make_output();
        HostStates result;
        resize(
            &result, make_const_ref(params_), StreamId{0}, 2 * out.size() + 1);
        // State storage is uninitialized: mark all slots inactive
        for (auto tid : range(TrackSlotId{result.size()}))
        {
            result.data.track_id[tid] = {};
        }
        for (auto i : range(out.size()))
        {
            TrackSlotId const tid{2 * i + 1};
            auto& data = result.data;
            data.track_id[tid] = out.track_id[i];
            data.energy[tid] = energy_scale * out.energy[i];
            data.time[tid] = out.time[i];
            data.weight[tid] = 1;
            data.pos[tid] = out.pos[i];
            data.dir[tid] = out.dir[i];
            data.particle_id[tid] = ParticleId(i % 2);
        }
        return result;
    }

    HostVal<OnloadParamsData> params_;
};

//---------------------------------------------------------------------------//
TEST_F(OnloadProcessorTest, construct)
{
    {
        // No particles: track reconstruction is disabled
        OnloadProcessor process_steps{{}};
        EXPECT_FALSE(process_steps.track_reconstruction());
    }
    {
        OnloadProcessor process_steps{this->make_particles()};
        EXPECT_TRUE(process_steps.track_reconstruction());
    }
}

//---------------------------------------------------------------------------//
TEST_F(OnloadProcessorTest, output)
{
    OnloadProcessor process_steps{this->make_particles()};
    auto const out = this->make_output();

    // Process a single step or a test output directly
    process_steps(out, 0);
    process_steps(out);

    // An empty output is a null-op
    process_steps(OnloadStepOutput{});

    if (CELERITAS_DEBUG)
    {
        EXPECT_THROW(process_steps(out, out.size()), DebugError);
    }
}

//---------------------------------------------------------------------------//
TEST_F(OnloadProcessorTest, host)
{
    StepProcessor<OnloadStepOutput, OnloadStateData> process_steps{
        std::make_unique<OnloadProcessor>(this->make_particles())};
    auto host_states = this->make_host_states();

    // Host steps are processed immediately
    process_steps.process_steps(make_ref(host_states));
    EXPECT_FALSE(process_steps.has_pending_steps());
    process_steps.process_steps(make_ref(host_states));
    EXPECT_EQ(6, process_steps.exchange_count());
    EXPECT_EQ(0, process_steps.exchange_count());

    // Inactive slots are not processed
    host_states.data.track_id[TrackSlotId{3}] = {};
    process_steps.process_steps(make_ref(host_states));
    EXPECT_EQ(2, process_steps.exchange_count());

    // No active slots
    for (auto tid : range(TrackSlotId{host_states.size()}))
    {
        host_states.data.track_id[tid] = {};
    }
    process_steps.process_steps(make_ref(host_states));
    EXPECT_EQ(0, process_steps.exchange_count());

    // Device-only operations are no-ops without pending steps
    process_steps.copy_pending_steps();
    process_steps.process_copied_steps();
    process_steps.process_copied_steps_if_ready();
    EXPECT_FALSE(process_steps.has_pending_steps());
    EXPECT_EQ(0, process_steps.exchange_count());
}

//---------------------------------------------------------------------------//
TEST_F(OnloadProcessorTest, TEST_IF_CELER_DEVICE(deferred_device))
{
    StepProcessor<OnloadStepOutput, OnloadStateData> process_steps{
        std::make_unique<OnloadProcessor>(this->make_particles())};
    EXPECT_FALSE(process_steps.has_pending_steps());
    process_pending(process_steps);
    EXPECT_EQ(0, process_steps.exchange_count());

    auto host_states = this->make_host_states();

    celeritas::device().create_streams(1);
    DeviceStates device_states;
    resize(&device_states,
           make_const_ref(params_),
           StreamId{0},
           host_states.size());
    device_states.data = host_states.data;

    // Allocate the pinned output at setup rather than on the first step
    process_steps.reserve(make_ref(device_states));
    EXPECT_FALSE(process_steps.has_pending_steps());

    process_steps.compact_steps(make_ref(device_states));
    EXPECT_TRUE(process_steps.has_pending_steps());

    if (CELERITAS_DEBUG)
    {
        // Compaction can't be enqueued twice without a copy
        EXPECT_THROW(process_steps.compact_steps(make_ref(device_states)),
                     DebugError);
        EXPECT_THROW(process_steps.exchange_count(), DebugError);
        // Reallocating could free memory that pending copies target
        EXPECT_THROW(process_steps.reserve(make_ref(device_states)),
                     DebugError);
        // Host steps can't overwrite the output while device steps pend
        EXPECT_THROW(process_steps.process_steps(make_ref(host_states)),
                     DebugError);
        EXPECT_TRUE(process_steps.has_pending_steps());
    }

    process_pending(process_steps);
    EXPECT_FALSE(process_steps.has_pending_steps());
    EXPECT_EQ(3, process_steps.exchange_count());

    // An empty batch must clear the previous output, not deliver it again
    for (auto tid : range(TrackSlotId{host_states.size()}))
    {
        host_states.data.track_id[tid] = {};
    }
    device_states.data = host_states.data;
    process_steps.compact_steps(make_ref(device_states));
    EXPECT_TRUE(process_steps.has_pending_steps());
    process_pending(process_steps);
    EXPECT_FALSE(process_steps.has_pending_steps());
    EXPECT_EQ(0, process_steps.exchange_count());

    // Copying the next step processes the previous one first
    auto set_device_steps = [&](real_type scale) {
        host_states = this->make_host_states(scale);
        device_states.data = host_states.data;
    };
    set_device_steps(2);
    process_steps.compact_steps(make_ref(device_states));
    celeritas::device().stream(StreamId{0}).sync();
    process_steps.copy_pending_steps();
    EXPECT_TRUE(process_steps.has_pending_steps());

    set_device_steps(3);
    process_steps.compact_steps(make_ref(device_states));
    celeritas::device().stream(StreamId{0}).sync();
    process_steps.copy_pending_steps();
    EXPECT_TRUE(process_steps.has_pending_steps());

    celeritas::device().memcpy_stream(StreamId{0}).sync();
    process_steps.process_copied_steps_if_ready();
    EXPECT_FALSE(process_steps.has_pending_steps());
    EXPECT_EQ(6, process_steps.exchange_count());

    // Processing without a pending copy is a null-op
    process_steps.process_copied_steps();
    process_steps.process_copied_steps_if_ready();
    EXPECT_EQ(0, process_steps.exchange_count());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
