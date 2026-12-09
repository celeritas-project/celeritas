//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/DeviceValue.test.cc
//---------------------------------------------------------------------------//
#include "corecel/data/DeviceValue.hh"

#include <utility>

#include "corecel/data/AsyncSnapshot.hh"
#include "corecel/sys/Device.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//
struct Pair
{
    int first{};
    double second{};
};

//---------------------------------------------------------------------------//

TEST(DeviceValueTest, host)
{
    DeviceValue<Pair> dv;
    EXPECT_FALSE(dv);
    EXPECT_FALSE(dv.stream_id());

    if (!CELER_USE_DEVICE)
    {
        // Allocation fails without a device
        if (CELERITAS_DEBUG)
        {
            EXPECT_THROW((DeviceValue<Pair>{Pair{1, 2.0}}), DebugError);
        }
        else
        {
            EXPECT_THROW((DeviceValue<Pair>{Pair{1, 2.0}}), RuntimeError);
        }
    }
}

TEST(DeviceValueTest, TEST_IF_CELER_DEVICE(device))
{
    DeviceValue<Pair> dv{Pair{1, 2.5}};
    ASSERT_TRUE(dv);
    EXPECT_FALSE(dv.stream_id());
    {
        Pair result = dv.copy_to_host();
        EXPECT_EQ(1, result.first);
        EXPECT_EQ(2.5, result.second);
    }

    // Overwrite
    dv.assign(Pair{3, 4.5});
    EXPECT_EQ(3, dv.copy_to_host().first);

    // Observers point to the device data
    EXPECT_EQ(dv.data(), make_observer(dv).get());
    EXPECT_EQ(dv.data(), make_observer(std::as_const(dv)).get());

    // Swap and move keep the device pointer
    Pair* orig_ptr = dv.data();
    DeviceValue<Pair> other;
    swap(dv, other);
    EXPECT_FALSE(dv);
    EXPECT_EQ(orig_ptr, other.data());

    DeviceValue<Pair> moved{std::move(other)};
    EXPECT_FALSE(other);
    EXPECT_EQ(orig_ptr, moved.data());
    EXPECT_EQ(3, moved.copy_to_host().first);
}

TEST(DeviceValueTest, TEST_IF_CELER_DEVICE(device_stream))
{
    device().create_streams(1);
    StreamId const sid{0};

    // Uninitialized allocation, then assignment
    DeviceValue<Pair> dv{sid};
    ASSERT_TRUE(dv);
    EXPECT_EQ(sid, dv.stream_id());
    dv.assign(Pair{5, 6.5});
    EXPECT_EQ(5, dv.copy_to_host().first);

    // Asynchronous load into a snapshot
    AsyncSnapshot<Pair> snapshot;
    snapshot.load_async(dv);
    EXPECT_EQ(5, snapshot.wait().first);
    EXPECT_EQ(6.5, snapshot.value().second);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
