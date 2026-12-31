//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celer-g4/GeantDiagnostics.cc
//---------------------------------------------------------------------------//
#include "GeantDiagnostics.hh"

#include "corecel/io/Logger.hh"
#include "corecel/io/OutputInterfaceAdapter.hh"
#include "corecel/io/OutputRegistry.hh"
#include "corecel/sys/MultiExceptionHandler.hh"
#include "celeritas/Types.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/user/StepDiagnostic.hh"

#include "GlobalSetup.hh"
#include "RunInputIO.json.hh"

namespace celeritas
{
namespace app
{
//---------------------------------------------------------------------------//
/*!
 * Construct from shared Celeritas params on the main thread.
 */
GeantDiagnostics::GeantDiagnostics(SharedParams const& params)
{
    CELER_EXPECT(params);
    CELER_LOG(status) << "Initializing Geant4 diagnostics";

    // Get output registry
    auto const& output_reg = params.output_reg();
    CELER_ASSERT(output_reg);
    size_type num_threads = params.num_streams();

    auto& global_setup = *GlobalSetup::Instance();
    if (global_setup.StepDiagnostic())
    {
        // Create the track step diagnostic and add to output registry
        auto num_bins = GlobalSetup::Instance()->GetStepDiagnosticBins();
        step_diagnostic_
            = std::make_shared<GeantStepDiagnostic>(num_bins, num_threads);
        output_reg->insert(step_diagnostic_);

        // Add the Celeritas step diagnostic if Celeritas offloading is enabled
        if (params.mode() == SharedParams::Mode::enabled)
        {
            StepDiagnostic::make_and_insert(*params.Params(), num_bins);
        }
    }

    // Save input options
    output_reg->insert(OutputInterfaceAdapter<RunInput>::from_const_ref(
        OutputInterface::Category::input, "*", global_setup.input()));

    // Create shared exception handler
    meh_ = std::make_shared<MultiExceptionHandler>();

    CELER_ENSURE(*this);
}

//---------------------------------------------------------------------------//
/*!
 * Clear diagnostics at the end of the run.
 *
 * This must be executed exactly *once* across all threads and at the end of
 * the run.
 */
void GeantDiagnostics::Finalize()
{
    // Reset all data
    if (meh_ && !meh_->empty())
    {
        auto expiring = std::exchange(*this, GeantDiagnostics{});
        CELER_LOG(debug)
            << "Finalizing diagnostics: rethrowing saved exception";
        log_and_rethrow(std::move(*expiring.meh_));
    }
    CELER_LOG(debug) << "Resetting diagnostics";
    *this = {};

    CELER_ENSURE(!*this);
}

//---------------------------------------------------------------------------//
}  // namespace app
}  // namespace celeritas
