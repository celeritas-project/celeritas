//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantLocalStep.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/GeantLocalStep.hh"

#include <limits>
#include <G4Step.hh>
#include <G4StepPoint.hh>
#include <G4TouchableHistory.hh>

#include "corecel/cont/Range.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace test
{
//---------------------------------------------------------------------------//

TEST(GeantLocalStepTest, allocate)
{
    GeantLocalStep local;
    auto& step = local.step();
    EXPECT_TRUE(step.GetSecondary());
    EXPECT_EQ(-std::numeric_limits<double>::infinity(),
              step.GetNonIonizingEnergyDeposit());

    for (auto sp : range(StepPoint::size_))
    {
        auto* g4sp = local.step_point(sp);
        ASSERT_TRUE(g4sp);
        EXPECT_EQ(fUserDefinedLimit, g4sp->GetStepStatus());
        EXPECT_EQ(std::numeric_limits<double>::infinity(),
                  g4sp->GetLocalTime());
        EXPECT_EQ(std::numeric_limits<double>::infinity(), g4sp->GetSafety());

        // Touchable is shared between the step point and the local step
        EXPECT_EQ(g4sp->GetTouchable(), &local.touchable(sp));
    }
    EXPECT_NE(&local.touchable(StepPoint::pre),
              &local.touchable(StepPoint::post));
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
