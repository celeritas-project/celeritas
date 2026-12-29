//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/GeantLocalStep.cc
//---------------------------------------------------------------------------//
#include "GeantLocalStep.hh"

#include <limits>
#include <G4Step.hh>
#include <G4StepPoint.hh>
#include <G4TouchableHistory.hh>
#include <G4Track.hh>

#include "corecel/Assert.hh"
#include "corecel/cont/Range.hh"

#include "GeantStepPointView.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Allocate and initialize the step, step points, and touchables.
 *
 * Unsupported attributes are set to invalid values.
 */
GeantLocalStep::GeantLocalStep() : step_{std::make_unique<G4Step>()}
{
    // Allocate secondary vector, needed to keep some SDs from crashing
    step_->NewSecondaryVector();

    // Set invalid values for unsupported SD attributes
    step_->SetNonIonizingEnergyDeposit(
        -std::numeric_limits<double>::infinity());

    for (auto sp : range(StepPoint::size_))
    {
        G4StepPoint& g4sp = this->step_point(sp);
        g4sp.SetStepStatus(fUserDefinedLimit);
        GeantStepPointView{g4sp}.clear_unsupported();

        // Create the touchable and share it with the step point
        touchable_[sp] = new G4TouchableHistory;
        handle_[sp] = touchable_[sp];
        g4sp.SetTouchableHandle(handle_[sp]);
    }
}

//---------------------------------------------------------------------------//
//! Destroy on the thread that created the step.
GeantLocalStep::~GeantLocalStep() = default;

//---------------------------------------------------------------------------//
/*!
 * Access a step point.
 */
G4StepPoint& GeantLocalStep::step_point(StepPoint sp)
{
    CELER_EXPECT(sp < StepPoint::size_);
    auto* result = sp == StepPoint::pre ? step_->GetPreStepPoint()
                                        : step_->GetPostStepPoint();
    CELER_ENSURE(result);
    return *result;
}

//---------------------------------------------------------------------------//
/*!
 * Access the touchable attached to a step point.
 */
GeantTouchableBase& GeantLocalStep::touchable(StepPoint sp)
{
    CELER_EXPECT(sp < StepPoint::size_);
    CELER_ENSURE(touchable_[sp]);
    return *touchable_[sp];
}

//---------------------------------------------------------------------------//
/*!
 * Attach a track to the step and the step to the track.
 */
void GeantLocalStep::set_track(G4Track& track)
{
    step_->SetTrack(&track);
    track.SetStep(step_.get());
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
