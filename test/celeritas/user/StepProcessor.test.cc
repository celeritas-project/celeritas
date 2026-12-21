//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/user/StepProcessor.hh"

#include <initializer_list>
#include <utility>
#include <vector>

#include "corecel/cont/Range.hh"
#include "corecel/data/Ref.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"
#include "celeritas/user/StepProcessor.t.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
//! Track IDs of each processed batch
using VecBatch = std::vector<std::vector<int>>;

//---------------------------------------------------------------------------//
/*!
 * Record the track IDs of each batch of steps.
 */
class StepRecorder
{
  public:
    using StepOutput = OnloadStepOutput;
    using StepStateHostRef = HostRef<OnloadStateData>;
    using StepStateDeviceRef = DeviceRef<OnloadStateData>;

    //! Save the track IDs in a batch
    void operator()(OnloadStepOutput const& out)
    {
        std::vector<int> ids;
        for (TrackId tid : out.track_id)
        {
            ids.push_back(static_cast<int>(tid.unchecked_get()));
        }
        batches_.push_back(std::move(ids));
    }

    //! Access all recorded batches
    VecBatch const& batches() const { return batches_; }

  private:
    VecBatch batches_;
};

using RecordingProcessor = StepProcessor<StepRecorder>;

//---------------------------------------------------------------------------//
class StepProcessorTest : public ::celeritas::test::Test
{
  protected:
    using HostStates = OnloadStateData<Ownership::value, MemSpace::host>;
    using DeviceStates = OnloadStateData<Ownership::value, MemSpace::device>;

    static constexpr size_type num_slots{8};

    void SetUp() override { params_.gamma_nuclear = true; }

    //! Build states with the given track IDs in every other track slot
    HostStates make_host_states(std::initializer_list<int> track_ids) const
    {
        CELER_EXPECT(2 * track_ids.size() <= num_slots);
        HostStates result;
        resize(&result, make_const_ref(params_), StreamId{0}, num_slots);

        // State storage is uninitialized: mark all slots inactive
        auto& data = result.data;
        for (auto tid : range(TrackSlotId{num_slots}))
        {
            data.track_id[tid] = {};
            data.particle_id[tid] = ParticleId{0};
            data.energy[tid] = units::MevEnergy{1};
            data.time[tid] = 0;
            data.weight[tid] = 1;
            data.pos[tid] = {0, 0, 0};
            data.dir[tid] = {0, 0, 1};
        }
        size_type slot{1};
        for (int id : track_ids)
        {
            data.track_id[TrackSlotId{slot}] = TrackId(id);
            slot += 2;
        }
        return result;
    }

    HostVal<OnloadParamsData> params_;
};

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, host)
{
    RecordingProcessor process{StepRecorder{}};
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ(0, process.exchange_steps());

    // Host steps are processed immediately
    auto states = this->make_host_states({3, 1, 4});
    process(make_ref(states));
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}}), process.consumer().batches());

    // An empty step isn't delivered and doesn't repeat the previous one
    states = this->make_host_states({});
    process(make_ref(states));
    EXPECT_EQ(1, process.consumer().batches().size());

    states = this->make_host_states({5, 9});
    process(make_ref(states));
    EXPECT_EQ((VecBatch{{3, 1, 4}, {5, 9}}), process.consumer().batches());

    // Steps are accumulated over batches and reset
    EXPECT_EQ(5, process.exchange_steps());
    EXPECT_EQ(0, process.exchange_steps());

    // Device-only operations are no-ops without pending steps
    process.copy_pending_steps();
    process.process_copied_steps();
    process.process_copied_steps_if_ready();
    EXPECT_EQ(2, process.consumer().batches().size());
    EXPECT_EQ(0, process.exchange_steps());
}

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, move)
{
    RecordingProcessor original{StepRecorder{}};
    auto states = this->make_host_states({3, 1});
    original(make_ref(states));

    // The consumer and step count are preserved
    RecordingProcessor process{std::move(original)};
    process(make_ref(states));
    EXPECT_EQ((VecBatch{{3, 1}, {3, 1}}), process.consumer().batches());
    EXPECT_EQ(4, process.exchange_steps());
}

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, TEST_IF_CELER_DEVICE(deferred_device))
{
    device().create_streams(1);

    RecordingProcessor process{StepRecorder{}};
    DeviceStates states;
    resize(&states, make_const_ref(params_), StreamId{0}, num_slots);
    process.reserve(make_ref(states));
    EXPECT_FALSE(process.has_pending_steps());

    // Launch a mock step, enqueue its compaction, and wait for completion
    auto step = [&](std::initializer_list<int> track_ids) {
        auto host_states = this->make_host_states(track_ids);
        states.data = host_states.data;
        process(make_ref(states));
        device().stream(StreamId{0}).sync();
    };

    // Compacting and copying don't process steps
    step({3, 1, 4});
    EXPECT_TRUE(process.has_pending_steps());
    process.copy_pending_steps();
    EXPECT_TRUE(process.has_pending_steps());
    EXPECT_EQ(VecBatch{}, process.consumer().batches());

    // Copying the next step processes the previous one first
    step({5, 9});
    EXPECT_EQ(VecBatch{}, process.consumer().batches());
    process.copy_pending_steps();
    EXPECT_TRUE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}}), process.consumer().batches());

    // Polling after the copy completes processes the remaining step
    device().memcpy_stream(StreamId{0}).sync();
    process.process_copied_steps_if_ready();
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}, {5, 9}}), process.consumer().batches());
    EXPECT_EQ(5, process.exchange_steps());

    // An empty step isn't delivered
    step({});
    process.copy_pending_steps();
    process.process_copied_steps();
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ(2, process.consumer().batches().size());
    EXPECT_EQ(0, process.exchange_steps());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
