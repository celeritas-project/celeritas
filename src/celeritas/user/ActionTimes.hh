//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/ActionTimes.hh
//---------------------------------------------------------------------------//
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "corecel/Types.hh"
#include "corecel/data/AuxInterface.hh"
#include "corecel/data/AuxStateVec.hh"
#include "celeritas/action/ActionTimer.hh"

namespace celeritas
{
class ActionRegistry;
class AuxParamsRegistry;

//---------------------------------------------------------------------------//
/*!
 * Manage state data for accumulating action times.
 *
 * This class allocates thread-local state data that can be used to accumulate
 * the time of each step action on each stream over the run. Because the class
 * that invokes the sequence of step actions should be shared across threads,
 * the action times are stored as auxiliary data rather than locally in that
 * class.
 *
 * \todo Add an end-gather action to merge across states?
 */
class ActionTimes : public AuxParamsInterface
{
  public:
    //!@{
    //! \name Type aliases
    using SPActionRegistry = std::shared_ptr<ActionRegistry>;
    using SPAuxParamsRegistry = std::shared_ptr<AuxParamsRegistry>;
    using MapStrDbl = std::unordered_map<std::string, double>;
    //!@}

  public:
    // Construct and add to the aux registry
    static std::shared_ptr<ActionTimes> make_and_insert(
        SPActionRegistry const&, SPAuxParamsRegistry const&, std::string label);

    // Construct from ID, actions and label
    ActionTimes(AuxId, SPActionRegistry const&, std::string label);

    //!@{
    //! \name Aux interface

    //! Short name for the aux data
    std::string_view label() const final { return label_; }
    //! Index of this class instance in its registry
    AuxId aux_id() const final { return aux_id_; }
    // Build core state data for a stream
    UPState create_state(MemSpace, StreamId, size_type) const final;
    //!@}

    // Access the state for any memory space
    ActionTimesStateBase const& state(AuxStateVec const&) const;

    // Access the state for a memory space (mutable)
    template<MemSpace M>
    inline ActionTimesState<M>& state(AuxStateVec&) const;

    // Create a map of action label to accumulated time
    MapStrDbl get_action_times(AuxStateVec const&) const;

    // Get the accumulated times and reset them
    MapStrDbl exchange_action_times(AuxStateVec&) const;

  private:
    AuxId aux_id_;
    std::weak_ptr<ActionRegistry> action_reg_;
    std::string label_;

    MapStrDbl make_map(std::vector<double> const& times) const;
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Access the state for a memory space (mutable).
 */
template<MemSpace M>
ActionTimesState<M>& ActionTimes::state(AuxStateVec& aux) const
{
    return get<ActionTimesState<M>>(aux, aux_id_);
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
