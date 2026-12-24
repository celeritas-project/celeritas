//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/OnloadSteps.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/user/OnloadSteps.hh"

#include <algorithm>
#include <vector>

#include "corecel/data/AsyncSnapshot.hh"
#include "corecel/data/ParamsDataStore.hh"
#include "corecel/data/Ref.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"
#include "celeritas/user/OnloadData.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
namespace
{
//---------------------------------------------------------------------------//
template<class C>
std::vector<int> extract_ids(C const& ids)
{
    std::vector<int> result(ids.size());
    std::transform(ids.begin(),
                   ids.end(),
                   result.begin(),
                   [](typename C::value_type const& v) {
                       return v ? static_cast<int>(v.unchecked_get()) : -1;
                   });
    return result;
}

//---------------------------------------------------------------------------//
template<class C>
std::vector<real_type> extract_values(C const& quantities)
{
    std::vector<real_type> result(quantities.size());
    std::transform(quantities.begin(),
                   quantities.end(),
                   result.begin(),
                   [](typename C::value_type const& q) { return q.value(); });
    return result;
}

//---------------------------------------------------------------------------//
template<class C>
std::vector<real_type> flatten(C const& vecs)
{
    std::vector<real_type> result;
    for (auto const& v : vecs)
    {
        result.insert(result.end(), v.begin(), v.end());
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Copy host steps.
 */
void copy_sync_steps(
    OnloadStepOutput* output,
    OnloadStateData<Ownership::reference, MemSpace::host> const& state)
{
    copy_steps(output, state);
}

//---------------------------------------------------------------------------//
/*!
 * Compact and copy device steps, waiting for the count in between.
 */
void copy_sync_steps(
    OnloadStepOutput* output,
    OnloadStateData<Ownership::reference, MemSpace::device> const& state)
{
    auto& stream = device().stream(state.stream_id);
    AsyncSnapshot<size_type> num_selected;
    compact_steps_async(state, num_selected);
    size_type num_valid = num_selected.wait();
    copy_compacted_steps_async(output, state, num_valid, stream);
    stream.sync();
}

//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
class OnloadStepsTest : public ::celeritas::test::Test
{
  protected:
    using HostStates = OnloadStateData<Ownership::value, MemSpace::host>;
    using DeviceStates = OnloadStateData<Ownership::value, MemSpace::device>;
    using HostParamsRef = HostCRef<OnloadParamsData>;

  protected:
    void SetUp() override
    {
        HostVal<OnloadParamsData> host_data;
        host_data.gamma_nuclear = true;
        host_data.electro_nuclear = true;
        params_ = ParamsDataStore<OnloadParamsData>(std::move(host_data));

        if (auto& d = celeritas::device())
        {
            // Copies happen asynchronously
            d.create_streams(1);
        }
    }

    HostParamsRef params() const { return params_.host_ref(); }

    /*!
     * Construct host states filled with values derived from the slot index.
     *
     * Every fifth slot (starting with slot 0) is inactive and has no track ID.
     */
    HostStates build_states(size_type count) const
    {
        CELER_EXPECT(count > 0);
        HostStates result;
        resize(&result, this->params(), StreamId{0}, count);
        auto& step = result.data;

        for (auto tid : range(TrackSlotId{result.size()}))
        {
            auto i = static_cast<real_type>(tid.get());
            step.track_id[tid] = tid.get() % 5 == 0 ? TrackId{}
                                                    : TrackId(10 * tid.get());
            step.energy[tid] = units::MevEnergy(i + real_type(0.5));
            step.time[tid] = 2 * i;
            step.weight[tid] = real_type(0.25);
            step.pos[tid] = Real3{i, 1, 2};
            step.dir[tid] = Real3{0, 0, 1};
            step.particle_id[tid] = ParticleId(tid.get() % 3);
        }
        return result;
    }

  private:
    ParamsDataStore<OnloadParamsData> params_;
};

//---------------------------------------------------------------------------//
TEST_F(OnloadStepsTest, params)
{
    HostVal<OnloadParamsData> data;
    EXPECT_TRUE(data);
    data.gamma_nuclear = false;
    EXPECT_TRUE(data);
    data.electro_nuclear = false;
    // No onloaded processes are enabled
    EXPECT_FALSE(data);
}

//---------------------------------------------------------------------------//
TEST_F(OnloadStepsTest, host_state)
{
    HostStates states;
    EXPECT_FALSE(states);
    EXPECT_EQ(0, states.size());

    resize(&states, this->params(), StreamId{0}, 8);
    EXPECT_TRUE(states);
    EXPECT_EQ(8, states.size());
    EXPECT_EQ(8, states.data.energy.size());
    EXPECT_EQ(8, states.data.time.size());
    EXPECT_EQ(8, states.data.weight.size());
    EXPECT_EQ(8, states.data.pos.size());
    EXPECT_EQ(8, states.data.dir.size());
    EXPECT_EQ(8, states.data.particle_id.size());

    // Compaction scratch space is only allocated on device
    EXPECT_EQ(0, states.scratch.size());
    EXPECT_TRUE(states.valid_id.empty());

    // References are valid states as well
    auto ref = make_ref(states);
    EXPECT_TRUE(ref);
    EXPECT_EQ(8, ref.size());
    EXPECT_EQ(StreamId{0}, ref.stream_id);
}

//---------------------------------------------------------------------------//
TEST_F(OnloadStepsTest, host)
{
    auto states = this->build_states(12);

    OnloadStepOutput output;
    EXPECT_FALSE(output);
    copy_steps(&output, make_ref(states));

    // Every slot with a track ID (all but slots 0, 5, 10) is selected, in
    // slot order
    EXPECT_TRUE(output);
    ASSERT_EQ(9, output.size());
    static int const expected_track[] = {10, 20, 30, 40, 60, 70, 80, 90, 110};
    EXPECT_VEC_EQ(expected_track, extract_ids(output.track_id));

    static real_type const expected_energy[]
        = {1.5, 2.5, 3.5, 4.5, 6.5, 7.5, 8.5, 9.5, 11.5};
    EXPECT_VEC_SOFT_EQ(expected_energy, extract_values(output.energy));

    static real_type const expected_time[] = {2, 4, 6, 8, 12, 14, 16, 18, 22};
    EXPECT_VEC_SOFT_EQ(expected_time, output.time);

    static real_type const expected_pos[] = {
        1, 1, 2, 2, 1, 2, 3, 1, 2, 4, 1,  2, 6, 1,
        2, 7, 1, 2, 8, 1, 2, 9, 1, 2, 11, 1, 2,
    };
    EXPECT_VEC_SOFT_EQ(expected_pos, flatten(output.pos));

    ASSERT_EQ(9, output.dir.size());
    for (auto const& d : output.dir)
    {
        EXPECT_VEC_SOFT_EQ((Real3{0, 0, 1}), d);
    }
}

//---------------------------------------------------------------------------//
TEST_F(OnloadStepsTest, host_reuse)
{
    auto states = this->build_states(12);

    OnloadStepOutput output;
    copy_steps(&output, make_ref(states));
    EXPECT_EQ(9, output.size());

    // Deactivate all but two tracks: output must shrink, not append
    for (auto tid : range(TrackSlotId{states.size()}))
    {
        if (tid.get() != 3 && tid.get() != 7)
        {
            states.data.track_id[tid] = {};
        }
    }
    copy_steps(&output, make_ref(states));
    EXPECT_EQ(2, output.size());
    static int const expected_track[] = {30, 70};
    EXPECT_VEC_EQ(expected_track, extract_ids(output.track_id));
    EXPECT_EQ(2, output.particle_id.size());
    EXPECT_EQ(2, output.energy.size());
    EXPECT_EQ(2, output.time.size());
    EXPECT_EQ(2, output.weight.size());
    EXPECT_EQ(2, output.pos.size());
    EXPECT_EQ(2, output.dir.size());

    // No active tracks results in an empty output
    states.data.track_id[TrackSlotId{3}] = {};
    states.data.track_id[TrackSlotId{7}] = {};
    copy_steps(&output, make_ref(states));
    EXPECT_FALSE(output);
    EXPECT_EQ(0, output.energy.size());
    EXPECT_EQ(0, output.time.size());
    EXPECT_EQ(0, output.pos.size());
    EXPECT_EQ(0, output.dir.size());
}

//---------------------------------------------------------------------------//
TEST_F(OnloadStepsTest, TEST_IF_CELER_DEVICE(device))
{
    size_type constexpr num_tracks = 300;

    DeviceStates device_states;
    resize(&device_states, this->params(), StreamId{0}, num_tracks);
    EXPECT_EQ(num_tracks, device_states.scratch.size());
    EXPECT_EQ(num_tracks, device_states.valid_id.size());

    auto host_states = this->build_states(num_tracks);
    device_states.data = host_states.data;
    ASSERT_EQ(num_tracks, device_states.size());
    ASSERT_TRUE(static_cast<bool>(device_states));

    // Construct reference values
    OnloadStepOutput host_output;
    copy_sync_steps(&host_output, make_ref(host_states));
    EXPECT_EQ(240, host_output.size());

    // Reserve output so that copies don't reallocate pinned memory
    OnloadStepOutput output;
    reserve_compacted_steps(&output, make_ref(device_states));
    EXPECT_LE(num_tracks, output.track_id.capacity());
    EXPECT_LE(num_tracks, output.particle_id.capacity());
    EXPECT_LE(num_tracks, output.energy.capacity());
    EXPECT_LE(num_tracks, output.time.capacity());
    EXPECT_LE(num_tracks, output.weight.capacity());
    EXPECT_LE(num_tracks, output.pos.capacity());
    EXPECT_LE(num_tracks, output.dir.capacity());
    EXPECT_EQ(0, output.size());

    // Perform reduction on device and copy back to host
    copy_sync_steps(&output, make_ref(device_states));

    EXPECT_VEC_EQ(host_output.track_id, output.track_id);
    EXPECT_VEC_EQ(host_output.particle_id, output.particle_id);
    EXPECT_VEC_EQ(host_output.energy, output.energy);
    EXPECT_VEC_EQ(host_output.time, output.time);
    EXPECT_VEC_EQ(host_output.weight, output.weight);
    EXPECT_VEC_EQ(host_output.pos, output.pos);
    EXPECT_VEC_EQ(host_output.dir, output.dir);

    // No active tracks results in an empty output
    for (auto tid : range(TrackSlotId{num_tracks}))
    {
        host_states.data.track_id[tid] = {};
    }
    device_states.data = host_states.data;
    copy_sync_steps(&output, make_ref(device_states));
    EXPECT_FALSE(output);
    EXPECT_EQ(0, output.energy.size());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
