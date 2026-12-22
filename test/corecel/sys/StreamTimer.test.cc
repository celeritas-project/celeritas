//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/sys/StreamTimer.test.cc
//---------------------------------------------------------------------------//
#include "corecel/sys/StreamTimer.hh"

#include <chrono>
#include <thread>
#include <vector>

#include "corecel/sys/Device.hh"
#include "corecel/sys/Stopwatch.hh"
#include "corecel/sys/Stream.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
constexpr double ms_to_s = 0.001;

void sleep_host_kernel(void* user_data)
{
    CELER_EXPECT(user_data);
    auto const* duration_ms = static_cast<int const*>(user_data);
    std::this_thread::sleep_for(std::chrono::milliseconds(*duration_ms));
}

//---------------------------------------------------------------------------//

class StreamTimerTest : public ::celeritas::test::Test
{
};

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//

TEST_F(StreamTimerTest, TEST_IF_CELER_DEVICE(device))
{
    device().create_streams(1);
    StreamId const sid{0};
    Stream& s = device().stream(sid);
    ASSERT_TRUE(s);
    StreamTimer timer{device(), sid};

    // Lifetime must exceed the asynchronous host function calls
    static int const long_ms = 40;
    static int const short_ms = 10;
    static int const untimed_ms = 100;

    std::vector<double> accum(3, 0.0);
    Stopwatch get_record_time;
    for (int step = 0; step < 2; ++step)
    {
        timer.start();
        // Index 2: long
        s.launch_host_func(sleep_host_kernel, const_cast<int*>(&long_ms));
        timer.stop(TimerId{2});
        // Index 0: short, back-to-back with the previous interval
        s.launch_host_func(sleep_host_kernel, const_cast<int*>(&short_ms));
        timer.stop(TimerId{0});
        // Untimed work between intervals
        s.launch_host_func(sleep_host_kernel, const_cast<int*>(&untimed_ms));
        timer.start();
        // Index 2 again: no work
        timer.stop(TimerId{2});
        EXPECT_EQ(3 * (step + 1), timer.num_pending());
    }
    // Recording should not have blocked: 300 ms of work is enqueued
    EXPECT_LT(get_record_time(), untimed_ms * ms_to_s);

    if (CELERITAS_DEBUG)
    {
        // Accumulator must have space for every pending ID
        std::vector<double> too_small(2, 0.0);
        EXPECT_THROW(timer.flush(make_span(too_small)), DebugError);
        EXPECT_EQ(6, timer.num_pending());
    }

    // Flushing blocks, adds, and clears
    timer.flush(make_span(accum));
    EXPECT_EQ(0, timer.num_pending());
    double const tol = 0.25;
    EXPECT_SOFT_NEAR(2 * short_ms * ms_to_s, accum[0], tol);
    EXPECT_EQ(0, accum[1]);
    // Untimed work must be excluded
    EXPECT_SOFT_NEAR(2 * long_ms * ms_to_s, accum[2], tol);
    EXPECT_LT(accum[2], 2 * (long_ms + short_ms) * ms_to_s);

    // Flushing again does nothing
    auto expected = accum;
    timer.flush(make_span(accum));
    EXPECT_VEC_SOFT_EQ(expected, accum);

    // Events are reused after flushing
    timer.start();
    s.launch_host_func(sleep_host_kernel, const_cast<int*>(&short_ms));
    timer.stop(TimerId{1});
    EXPECT_EQ(1, timer.num_pending());
    timer.clear();
    EXPECT_EQ(0, timer.num_pending());
    timer.flush(make_span(accum));
    EXPECT_EQ(0, accum[1]);

    // A shorter sequence reuses the first events of the pool: flushing must
    // wait on its last marker rather than the last event in the pool
    timer.start();
    s.launch_host_func(sleep_host_kernel, const_cast<int*>(&short_ms));
    timer.stop(TimerId{1});
    timer.flush(make_span(accum));
    EXPECT_SOFT_NEAR(short_ms * ms_to_s, accum[1], tol);
    s.sync();
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
