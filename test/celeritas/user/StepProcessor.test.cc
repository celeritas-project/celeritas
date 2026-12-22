//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/StepProcessor.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/user/StepProcessor.hh"

#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corecel/Macros.hh"
#include "corecel/ScopedLogStorer.hh"
#include "corecel/cont/Range.hh"
#include "corecel/data/Ref.hh"
#include "corecel/io/Logger.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"
#include "celeritas/user/OnloadData.hh"
#include "celeritas/user/OnloadSteps.hh"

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
 *
 * Like the production consumers, this can't be copied or moved.
 */
class StepRecorder
{
  public:
    StepRecorder() = default;
    CELER_DELETE_COPY_MOVE(StepRecorder);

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

//---------------------------------------------------------------------------//
class StepProcessorTest : public ::celeritas::test::Test
{
  protected:
    using Processor = StepProcessor<OnloadStepOutput, OnloadStateData>;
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
    StepRecorder record_;
};

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, host)
{
    Processor process;
    EXPECT_FALSE(process.has_pending_steps());

    // Host steps are copied without being processed
    auto states = this->make_host_states({3, 1, 4});
    process.copy_steps(make_ref(states));
    EXPECT_TRUE(process.has_pending_steps());
    EXPECT_TRUE(process.has_unprocessed_steps());
    EXPECT_EQ(VecBatch{}, record_.batches());
    if (CELERITAS_DEBUG)
    {
        // Unprocessed steps can't be overwritten
        EXPECT_THROW(process.copy_steps(make_ref(states)), DebugError);
    }

    // The copy is independent of the state
    states = this->make_host_states({});
    EXPECT_EQ(3, process.process_copied_steps(record_));
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}}), record_.batches());

    // Steps are processed only once
    EXPECT_EQ(0, process.process_copied_steps(record_));
    EXPECT_EQ(1, record_.batches().size());

    // An empty step isn't delivered and doesn't repeat the previous one
    process.copy_steps(make_ref(states));
    EXPECT_TRUE(process.has_unprocessed_steps());
    EXPECT_EQ(0, process.process_copied_steps(record_));
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ(1, record_.batches().size());

    // Copied host steps are always ready
    states = this->make_host_states({5, 9});
    process.copy_steps(make_ref(states));
    EXPECT_EQ(2, process.process_copied_steps_if_ready(record_));
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}, {5, 9}}), record_.batches());

    // A different consumer can be used for each batch
    states = this->make_host_states({2});
    process.copy_steps(make_ref(states));
    size_type num_steps{0};
    EXPECT_EQ(1, process.process_copied_steps([&](auto const& out) {
        num_steps += out.size();
    }));
    EXPECT_EQ(1, num_steps);

    // These are no-ops without pending steps
    process.copy_pending_steps();
    EXPECT_EQ(0, process.process_copied_steps(record_));
    EXPECT_EQ(0, process.process_copied_steps_if_ready(record_));
    EXPECT_EQ(2, record_.batches().size());
}

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, host_consumer_error)
{
    Processor process;
    auto states = this->make_host_states({3, 1, 4});
    process.copy_steps(make_ref(states));

    // Steps are still unprocessed if the consumer fails
    auto fail = [](OnloadStepOutput const&) {
        throw std::runtime_error("consumer failed");
    };
    EXPECT_THROW(process.process_copied_steps(fail), std::runtime_error);
    EXPECT_TRUE(process.has_unprocessed_steps());
    EXPECT_EQ(3, process.process_copied_steps(record_));
    EXPECT_FALSE(process.has_unprocessed_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}}), record_.batches());
}

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, host_lost_steps)
{
    ScopedLogStorer scoped_log{&self_logger(), LogLevel::error};
    auto destroy_after_copy = [&](std::initializer_list<int> track_ids) {
        std::optional<Processor> process{std::in_place};
        auto states = this->make_host_states(track_ids);
        process->copy_steps(make_ref(states));
        process.reset();
    };

    // Nothing is lost if no steps were selected
    destroy_after_copy({});
    EXPECT_TRUE(scoped_log.empty()) << scoped_log;

    destroy_after_copy({3, 1, 4});
    static char const* const expected_messages[]
        = {"Lost 3 unprocessed steps while destroying step processor"};
    EXPECT_VEC_EQ(expected_messages, scoped_log.messages());
    static char const* const expected_levels[] = {"error"};
    EXPECT_VEC_EQ(expected_levels, scoped_log.levels());
}

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, TEST_IF_CELER_DEVICE(device_lost_steps))
{
    device().create_streams(1);

    ScopedLogStorer scoped_log{&self_logger(), LogLevel::error};
    {
        DeviceStates states;
        resize(&states, make_const_ref(params_), StreamId{0}, num_slots);
        Processor process;
        process.reserve(make_ref(states));
        auto compact = [&](std::initializer_list<int> track_ids) {
            auto host_states = this->make_host_states(track_ids);
            states.data = host_states.data;
            process.compact_steps(make_ref(states));
            device().stream(StreamId{0}).sync();
        };

        // Leave one copied batch and one compacted batch
        compact({3, 1, 4});
        process.copy_pending_steps();
        compact({5, 9});
    }
    static char const* const expected_messages[]
        = {"Lost 5 unprocessed steps while destroying step processor"};
    EXPECT_VEC_EQ(expected_messages, scoped_log.messages());
}

//---------------------------------------------------------------------------//
TEST_F(StepProcessorTest, TEST_IF_CELER_DEVICE(deferred_device))
{
    device().create_streams(1);

    Processor process;
    DeviceStates states;
    resize(&states, make_const_ref(params_), StreamId{0}, num_slots);
    process.reserve(make_ref(states));
    EXPECT_FALSE(process.has_pending_steps());

    // Launch a "step" and wait for its compaction
    auto step = [&](std::initializer_list<int> track_ids) {
        auto host_states = this->make_host_states(track_ids);
        states.data = host_states.data;
        process.compact_steps(make_ref(states));
        device().stream(StreamId{0}).sync();
    };

    // Compacting and copying don't process steps
    step({3, 1, 4});
    EXPECT_TRUE(process.has_pending_steps());
    EXPECT_FALSE(process.has_unprocessed_steps());
    EXPECT_EQ(0, process.process_copied_steps(record_));
    auto check_preconditions = [&] {
        // Pending steps can't be overwritten or reallocated
        auto host_states = this->make_host_states({2});
        EXPECT_THROW(process.copy_steps(make_ref(host_states)), DebugError);
        EXPECT_THROW(process.reserve(make_ref(states)), DebugError);
        EXPECT_TRUE(process.has_pending_steps());
    };
    if (CELERITAS_DEBUG)
    {
        // Compacted steps must be copied before compacting again
        EXPECT_THROW(process.compact_steps(make_ref(states)), DebugError);
        check_preconditions();
    }
    process.copy_pending_steps();
    EXPECT_TRUE(process.has_pending_steps());
    EXPECT_TRUE(process.has_unprocessed_steps());
    if (CELERITAS_DEBUG)
    {
        check_preconditions();
    }
    EXPECT_EQ(VecBatch{}, record_.batches());

    // The next step can be compacted before the previous one is processed
    step({5, 9});
    EXPECT_TRUE(process.has_unprocessed_steps());
    if (CELERITAS_DEBUG)
    {
        // Unprocessed steps can't be overwritten by the next copy
        EXPECT_THROW(process.copy_pending_steps(), DebugError);
    }
    EXPECT_EQ(3, process.process_copied_steps(record_));
    EXPECT_FALSE(process.has_unprocessed_steps());
    EXPECT_TRUE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}}), record_.batches());

    // Polling after the copy completes processes the remaining step
    process.copy_pending_steps();
    device().memcpy_stream(StreamId{0}).sync();
    EXPECT_EQ(2, process.process_copied_steps_if_ready(record_));
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ((VecBatch{{3, 1, 4}, {5, 9}}), record_.batches());

    // An empty step isn't delivered
    step({});
    process.copy_pending_steps();
    EXPECT_EQ(0, process.process_copied_steps(record_));
    EXPECT_FALSE(process.has_pending_steps());
    EXPECT_EQ(2, record_.batches().size());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
