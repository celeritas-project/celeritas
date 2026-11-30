//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/ActionTimes.cc
//---------------------------------------------------------------------------//
#include "ActionTimes.hh"

#include "corecel/cont/Range.hh"
#include "corecel/data/AuxParamsRegistry.hh"
#include "corecel/sys/ActionRegistry.hh"
#include "corecel/sys/Device.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct and add to the aux registry.
 */
std::shared_ptr<ActionTimes> ActionTimes::make_and_insert(
    SPActionRegistry const& actions,
    SPAuxParamsRegistry const& aux,
    std::string label)
{
    auto result = std::make_shared<ActionTimes>(
        aux->next_id(), actions, std::move(label));
    aux->insert(result);
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Construct from ID, actions and label.
 */
ActionTimes::ActionTimes(
    AuxId aux_id, SPActionRegistry const& action_reg, std::string label)
    : aux_id_(aux_id), action_reg_(action_reg), label_(std::move(label))
{
    CELER_EXPECT(aux_id_);
    CELER_EXPECT(action_reg);
}

//---------------------------------------------------------------------------//
/*!
 * Build core state data for a stream.
 *
 * Device states time actions asynchronously using events on the given stream.
 */
auto ActionTimes::create_state(MemSpace m, StreamId sid, size_type) const
    -> UPState
{
    auto num_actions = action_reg_.lock()->num_actions();
    if (m == MemSpace::host)
    {
        return std::make_unique<ActionTimesState<MemSpace::host>>(num_actions);
    }
    CELER_ASSERT(m == MemSpace::device);
    CELER_VALIDATE(celeritas::device(),
                   << "cannot create device action timers: device is "
                      "disabled");
    return std::make_unique<ActionTimesState<MemSpace::device>>(num_actions,
                                                                sid);
}

//---------------------------------------------------------------------------//
/*!
 * Access the state for any memory space.
 */
ActionTimesStateBase const& ActionTimes::state(AuxStateVec const& aux) const
{
    return get<ActionTimesStateBase>(aux, aux_id_);
}

//---------------------------------------------------------------------------//
/*!
 * Create a map of action label to accumulated time.
 *
 * This waits for (but does not remove) the pending device times of the final
 * step, so the result includes every step timed so far.
 */
auto ActionTimes::get_action_times(AuxStateVec const& aux) const -> MapStrDbl
{
    return this->make_map(this->state(aux).get_times());
}

//---------------------------------------------------------------------------//
/*!
 * Get the accumulated times and reset them.
 *
 * Like \c get_action_times , this includes the pending device times.
 */
auto ActionTimes::exchange_action_times(AuxStateVec& aux) const -> MapStrDbl
{
    return this->make_map(
        get<ActionTimesStateBase>(aux, aux_id_).exchange_times());
}

//---------------------------------------------------------------------------//
/*!
 * Map action labels to nonzero times.
 */
auto ActionTimes::make_map(std::vector<double> const& times) const -> MapStrDbl
{
    MapStrDbl result;
    auto reg = action_reg_.lock();
    for (auto i : range(times.size()))
    {
        if (times[i] > 0)
        {
            result[std::string{reg->id_to_label(ActionId(i))}] = times[i];
        }
    }
    return result;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
