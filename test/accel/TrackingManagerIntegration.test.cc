//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file accel/TrackingManagerIntegration.test.cc
//---------------------------------------------------------------------------//
#include "accel/TrackingManagerIntegration.hh"

#include <atomic>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <string>
#include <string_view>
#include <FTFP_BERT.hh>
#include <G4Electron.hh>
#include <G4Gamma.hh>
#include <G4MuonMinus.hh>
#include <G4MuonPlus.hh>
#include <G4Positron.hh>
#include <G4RunManager.hh>
#include <G4Threading.hh>
#include <G4UImanager.hh>
#include <G4UserTrackingAction.hh>
#include <G4VModularPhysicsList.hh>

#include "corecel/ScopedLogStorer.hh"
#include "corecel/cont/Array.hh"
#include "corecel/io/Logger.hh"
#include "corecel/io/LoggerTypes.hh"
#include "corecel/sys/ThreadId.hh"
#include "geocel/GeantUtils.hh"
#include "geocel/UnitUtils.hh"
#include "celeritas/ext/GeantParticleView.hh"
#include "celeritas/ext/SimpleSensitiveDetector.hh"
#include "celeritas/g4/StateDependent.hh"
#include "celeritas/g4/Threading.hh"
#include "celeritas/global/CoreParams.hh"
#include "celeritas/global/CoreState.hh"
#include "celeritas/inp/Events.hh"
#include "celeritas/optical/CoreState.hh"
#include "celeritas/optical/DetectorData.hh"
#include "celeritas/optical/OpticalCollector.hh"
#include "celeritas/phys/PDGNumber.hh"
#include "celeritas/phys/PhysicsParams.hh"
#include "accel/LocalTransporter.hh"
#include "accel/SetupOptions.hh"
#include "accel/SharedParams.hh"
#include "accel/TrackingManagerConstructor.hh"
#include "accel/detail/IntegrationSingleton.hh"

#include "IntegrationTestBase.hh"
#include "TestMacros.hh"
#include "celeritas_test.hh"

using TMI = celeritas::TrackingManagerIntegration;
using namespace std::string_view_literals;

namespace celeritas
{
namespace test
{
namespace
{
//! Query thread-local data to determine whether the thread is running
bool is_running_events()
{
    return !G4Threading::IsMasterThread()
           || !G4Threading::IsMultithreadedApplication();
}

/*!
 * Count particle types.
 */
class CounterTrackingAction final : public G4UserTrackingAction
{
  public:
    void PreUserTrackingAction(G4Track const* t) final
    {
        GeantParticleView particle{*t->GetParticleDefinition()};

        if (particle.pdg() == pdg::electron())
        {
            ++num_electrons_;
        }
        if (particle.pdg() == pdg::positron())
        {
            ++num_positrons_;
        }
        else if (particle.is_optical_photon())
        {
            ++num_photons_;
        }
    }
    std::size_t num_photons() const { return num_photons_; }
    std::size_t num_electrons() const { return num_electrons_; }
    std::size_t num_positrons() const { return num_positrons_; }

  private:
    std::size_t num_photons_{};
    std::size_t num_electrons_{};
    std::size_t num_positrons_{};
};
}  // namespace

//---------------------------------------------------------------------------//
// TEST BASE
//---------------------------------------------------------------------------//
/*!
 * Test the TrackingManagerIntegration (TMI).
 *
 * The tracking manager will:
 * - Add a physics constructor that sets up tracking managers for the supported
 *   particles
 * - Set up Celeritas shared data on the main thread and local data on the
 *   worker threads via automatic Geant4 state hooks: no explicit
 *   BeginOfRunAction/EndOfRunAction calls are needed
 * - Clean up local data at end of run and shared data at end of program
 */
class TMITestBase : virtual public IntegrationTestBase
{
    using Base = IntegrationTestBase;

  protected:
    UPPhysicsList make_physics_list() const override
    {
        auto physics = Base::make_physics_list();
        CELER_ASSERT(physics);
        physics->RegisterPhysics(
            new TrackingManagerConstructor(&TMI::Instance()));
        return physics;
    }
    void BeginOfRunAction(G4Run const*) override
    {
        // Auto hooks set up Celeritas: only run test-specified checks here
        if (check_during_run_)
        {
            check_during_run_();
        }
    }
    void EndOfRunAction(G4Run const*) override
    {
        // Auto hooks tear down Celeritas
    }
    void BeginOfEventAction(G4Event const*) override
    {
        std::scoped_lock lock{mutex_};
        ++num_local_events_[geant_stream()];
    }
    void EndOfEventAction(G4Event const*) override
    {
        if (!this->HasFatalFailure())
        {
            auto const& local_transport
                = detail::IntegrationSingleton::instance().local_track_offload();
            EXPECT_EQ(0, local_transport.GetBufferSize());
        }
    }

    //! Check wrapped RuntimeError caught by GeantExceptionHandler
    void caught_g4_runtime_error(RuntimeError const& e) override
    {
        if (!check_runtime_errors_)
        {
            // Let the base class manage and fail on the caught error
            return IntegrationTestBase::caught_g4_runtime_error(e);
        }
        CELER_EXPECT(std::string_view(e.details().which) == "Geant4"sv);

        static std::recursive_mutex exc_mutex;
        std::scoped_lock lock{exc_mutex};

        static std::regex extract_error{R"(runtime error:\s*(.+?)(?:\n|$))"};
        std::smatch match;
        std::string what = e.what();
        if (std::regex_search(what, match, extract_error))
        {
            CELER_ASSERT(match.size() > 1);
            exceptions_.push_back(match[1].str());
        }
        else
        {
            exceptions_.push_back(std::move(what));
        }
    }

    void TearDown() override
    {
        if (!exceptions_.empty())
        {
            FAIL() << exceptions_.size()
                   << " runtime errors were caught but not checked";
        }
    }

    //! Append caught exceptions in this local test rather than failing
    bool check_runtime_errors_{false};
    //! Exceptions that were caught by this test suite's error handler
    std::vector<std::string> exceptions_;

    std::mutex mutex_;
    std::function<void()> check_during_run_;
    std::map<StreamId, int> num_local_events_;
};

//---------------------------------------------------------------------------//
// LAR SPHERE (EM only)
//---------------------------------------------------------------------------//

class LarSphere : public LarSphereIntegrationMixin, public TMITestBase
{
  public:
    void BeginOfEventAction(G4Event const* event) override
    {
        TMITestBase::BeginOfEventAction(event);
        if (event->GetEventID() == 1)
        {
            for (auto i : range(event->GetNumberOfPrimaryVertex()))
            {
                G4PrimaryVertex* vtx = event->GetPrimaryVertex(i);
                for (auto j : range(vtx->GetNumberOfParticle()))
                {
                    G4PrimaryParticle* p = vtx->GetPrimary(j);
                    p->SetWeight(10.0);
                }
            }
        }
    }

    virtual void process_hit(G4Step const* step) override
    {
        LarSphereIntegrationMixin::process_hit(step);
        ASSERT_TRUE(step);

        // Check the weight is consistent with our modification at
        // begin-of-event
        auto event_id
            = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
        EXPECT_DOUBLE_EQ((event_id == 1 ? 10.0 : 1.0),
                         step->GetTrack()->GetWeight());
    }
};

/*!
 * Check that multiple sequential runs complete successfully.
 */
TEST_F(LarSphere, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();

    CELER_LOG(status) << "Beam on (first run)";
    rm.BeamOn(3);

    if (this->HasFatalFailure())
    {
        GTEST_SKIP() << "Skipping remaining tests since we've already failed";
    }

    CELER_LOG(status) << "Beam on (second run)";
    rm.BeamOn(1);

    // Check number of events
    int total_events{0};
    for (auto&& [sid, count] : num_local_events_)
    {
        total_events += count;
    }
    EXPECT_EQ(4, total_events);
}

/*!
 * Print out state dependent data using a thread-local state change monitor.
 */
TEST_F(LarSphere, state_dep)
{
    // Map stream to status changes: initialize with empty vectors for
    // main thread to record test event
    static std::map<StreamId, std::vector<std::string>> stream_state
        = {{StreamId{0}, {}}};
    // Record a change for the local stream ID
    static auto record_state_change
        = [](StreamId sid, GeantStateChange change) {
              if (change != GeantStateChange::unknown)
              {
                  static std::mutex mu;
                  std::scoped_lock lock{mu};
                  stream_state[sid].emplace_back(to_cstring(change));
              }
              CELER_LOG_LOCAL(debug) << sid << ": " << change;
          };
    // Record a testing event for all stream IDs from the test harness
    static auto record_test_event = [](std::string const& s) {
        for (auto& kv : stream_state)
        {
            kv.second.push_back(s);
        }
    };

    // Set a callback that constructs a raw state-dependent observer on every
    // thread, mirroring the legacy tracking-manager construction path.
    this->set_build_cb([](StreamId s) {
        // Create the state dependent on the local threads
        // NOTE that Geant4 state manager base class "registers" this pointer
        // and will deallocate it if it's not deregistered first.
        // StateDependent deregisters itself on terminal Notify, but this raw
        // observer is deliberately leaked because deleting it from inside its
        // callback is unsafe. Also note that this thread_local declaration
        // *must* be seen by each thread before it is used by that thread.
        static thread_local StateDependent* state_dep{
            new StateDependent{record_state_change}};

        ASSERT_NE(state_dep, nullptr);
        EXPECT_EQ(state_dep->local_stream(), s);
        CELER_LOG_LOCAL(debug)
            << "State dependent for " << state_dep->local_stream() << ": "
            << static_cast<void*>(&state_dep);
    });

    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    record_test_event("before-init");
    rm.Initialize();

    record_test_event("before-beamon");
    rm.BeamOn(2);

    if (this->HasFatalFailure())
    {
        GTEST_SKIP() << "Skipping remaining tests since we've already failed";
    }

    CELER_LOG(status) << "Beam on (second run)";
    record_test_event("before-beamon");
    rm.BeamOn(1);

    if (test_runman_type() == "serial")
    {
        std::vector<std::string> merged_status;
        for (auto&& [sid, all_state] : stream_state)
        {
            for (auto const& s : all_state)
            {
                merged_status.emplace_back(std::to_string(sid.get()) + ':' + s);
            }
        }
        static char const* const expected_status[] = {
            "0:before-init",   "0:initialize",    "0:begin_init",
            "0:internal_init", "0:internal_init", "0:internal_init",
            "0:end_init",      "0:begin_init",    "0:end_init",
            "0:before-beamon", "0:begin_init",    "0:end_init",
            "0:begin_run",     "0:begin_event",   "0:end_event",
            "0:begin_event",   "0:end_event",     "0:end_run",
            "0:before-beamon", "0:begin_init",    "0:end_init",
            "0:begin_run",     "0:begin_event",   "0:end_event",
            "0:end_run",
        };
        EXPECT_VEC_EQ(expected_status, merged_status);
    }

    rm.BeamOn(4);
    {
        EXPECT_FALSE(stream_state.empty());
        int total_events{0};
        for (auto&& [sid, all_state] : stream_state)
        {
            SCOPED_TRACE(sid ? ("worker " + std::to_string(*sid)) : "manager");
            // Convert ordered vector to counts
            std::map<std::string, int> state_counts;
            for (auto const& s : all_state)
            {
                ++state_counts[s];
            }

            // Initialization should happen only once
            EXPECT_EQ(state_counts["initialize"], 1);
            // Begin/end init should be the same: num runs plus 2 (phys + geo)
            EXPECT_EQ(state_counts["begin_run"] + 2,
                      state_counts["begin_init"]);
            EXPECT_EQ(2 + (sid == geant_main_stream()),
                      state_counts["internal_init"])
                << repr(all_state);
            EXPECT_EQ(state_counts["begin_init"], state_counts["end_init"]);

            if (this->test_runman_type() != "tasking"
                || num_local_events_[sid] > 0)
            {
                // Task manager can skip local begin/end run if no local events
                EXPECT_GT(state_counts["begin_run"], 0) << repr(all_state);
            }
            // Begin/end run should be the same
            EXPECT_EQ(state_counts["begin_run"], state_counts["end_run"]);

            // Begin/end event should be the same
            total_events += state_counts["begin_event"];
            EXPECT_EQ(num_local_events_[sid], state_counts["begin_event"])
                << repr(all_state);
            EXPECT_EQ(state_counts["begin_event"], state_counts["end_event"]);
        }
        EXPECT_EQ(2 + 1 + 4, total_events);
    }
}

/*!
 * Check that UI commands are correctly propagated to the Celeritas runtime.
 */
TEST_F(LarSphere, run_ui)
{
    auto& rm = this->run_manager();
    auto& tmi = TMI::Instance();

    EXPECT_EQ(tmi.GetMode(), OffloadMode::uninitialized);
    tmi.SetOptions(this->make_setup_options());
    EXPECT_NE(tmi.GetMode(), OffloadMode::uninitialized);

    std::atomic<int> check_count{0};

    auto& ui = *G4UImanager::GetUIpointer();
    if (SharedParams::GetMode() != OffloadMode::disabled)
    {
        ui.ApplyCommand("/celer/maxNumTracks 128");
        ui.ApplyCommand("/celer/maxInitializers 10000");

        check_during_run_ = [&check_count, &tmi] {
            EXPECT_NE(OffloadMode::uninitialized, tmi.GetMode());

            if (tmi.GetMode() == OffloadMode::enabled && is_running_events())
            {
                CELER_LOG_LOCAL(debug) << "Checking number of tracks";
                ++check_count;

                auto const& state = tmi.GetState();
                EXPECT_EQ(state.size(), 128);
            }
        };
    }
    else
    {
        check_during_run_ = [&check_count] {
            if (is_running_events())
            {
                ++check_count;
            }
        };
    }

    ui.ApplyCommand("/run/initialize");
    ui.ApplyCommand("/run/beamOn 2");

    EXPECT_EQ(get_geant_num_threads(rm), check_count.load());
}

/*!
 * Check that omitting the SetOptions call causes the expected errors.
 */
TEST_F(LarSphere, no_set_options)
{
    auto& rm = this->run_manager();
    TMI::Instance();
    check_runtime_errors_ = true;

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();

    std::vector<std::string> expected_exceptions = {
        "SetOptions or UI entries were not completely set before BeginRun",
    };
    if (G4Threading::IsMultithreadedApplication())
    {
        EXPECT_VEC_EQ(expected_exceptions, exceptions_);
    }
    else
    {
        EXPECT_EQ(0, exceptions_.size());
    }

    CELER_LOG(status) << "Run two events";
    rm.BeamOn(2);

    if (!G4Threading::IsMultithreadedApplication())
    {
        // Geant4 still starts the first local event if an error happens during
        // BeginOfRun
        expected_exceptions.push_back(
            R"(Celeritas was not initialized properly (maybe BeginOfRunAction was not called?))");
    }
    EXPECT_VEC_EQ(expected_exceptions, exceptions_);
    exceptions_.clear();
}

//---------------------------------------------------------------------------//
// AUTO HOOKS
//---------------------------------------------------------------------------//
/*!
 * Verify that StateDependent auto hooks drive init/finalize without
 * explicit BeginOfRunAction/EndOfRunAction calls.
 */
class TMIAutoHooks : public LarSphereIntegrationMixin, public TMITestBase
{
};

TEST_F(TMIAutoHooks, run)
{
    auto& singleton = detail::IntegrationSingleton::instance();
    auto& rm = this->run_manager();

    EXPECT_TRUE(singleton.auto_hooks_active());
    EXPECT_FALSE(singleton.shared_params());

    std::mutex verified_streams_mutex;
    std::vector<StreamId> verified_streams;
    singleton.set_verify_callback(
        [&verified_streams_mutex, &verified_streams](StreamId sid) {
            std::lock_guard<std::mutex> scoped_lock{verified_streams_mutex};
            verified_streams.push_back(sid);
        });

    TMI::Instance().SetOptions(this->make_setup_options());

    rm.Initialize();
    if (G4Threading::IsMultithreadedApplication())
    {
        // The MT manager/global lifecycle hook initializes shared params
        // during run-manager initialization.
        EXPECT_TRUE(singleton.shared_params());
    }
    else
    {
        // Serial state hooks initialize at BeamOn.
        EXPECT_FALSE(singleton.shared_params());
    }

    std::map<StreamId, int> init_stream_counts;
    for (StreamId sid : verified_streams)
    {
        ++init_stream_counts[sid];
    }

    constexpr int num_runs{2};
    for (int i = 0; i != num_runs; ++i)
    {
        rm.BeamOn(1);
    }

    if (G4Threading::IsMultithreadedApplication())
    {
        std::map<StreamId, int> stream_counts;
        for (StreamId sid : verified_streams)
        {
            ++stream_counts[sid];
        }

        bool found_local = false;
        for (auto&& [sid, count] : stream_counts)
        {
            found_local = found_local || static_cast<bool>(sid);
            auto init_count = init_stream_counts[sid];
            EXPECT_LE(init_count, 1);
            EXPECT_EQ(num_runs + init_count, count) << "unexpected local "
                                                       "setup count";
        }
        EXPECT_TRUE(found_local);
    }
    else
    {
        static StreamId const expected_streams[] = {StreamId{0}, StreamId{0}};
        EXPECT_VEC_EQ(expected_streams, verified_streams);
    }
}

//---------------------------------------------------------------------------//
// LEGACY MANUAL HOOKS
//---------------------------------------------------------------------------//
/*!
 * Call the legacy manual begin/end-of-run hooks from user run actions.
 *
 * Auto hooks drive Celeritas setup and teardown, so the manual calls should
 * be harmless no-ops that emit a one-time warning advising their removal.
 */
class LegacyTMIHooks : public LarSphereIntegrationMixin, public TMITestBase
{
  protected:
    void BeginOfRunAction(G4Run const* run) override
    {
        TMI::Instance().BeginOfRunAction(run);
    }
    void EndOfRunAction(G4Run const* run) override
    {
        TMI::Instance().EndOfRunAction(run);
    }
};

TEST_F(LegacyTMIHooks, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();

    CELER_LOG(status) << "Beam on (first run)";
    if (!G4Threading::IsMultithreadedApplication())
    {
        // Check the one-time warning advising removal of the manual calls.
        // Capture logs only in serial mode: ScopedLogStorer is not thread
        // safe, and in MT mode worker threads write to the world logger
        // concurrently.
        ScopedLogStorer scoped_log{&celeritas::world_logger()};
        rm.BeamOn(2);

        auto has_msg = [](std::string const& msg) {
            static auto expected_msg
                = R"(remove manual Celeritas BeginOfRunAction and EndOfRunAction)";
            return msg.find(expected_msg) != std::string::npos;
        };
        auto const& messages = scoped_log.messages();
        auto it = std::find_if(messages.begin(), messages.end(), has_msg);
        EXPECT_TRUE(it != messages.end())
            << "Expected auto-hooks warning not found in logs:\n"
            << scoped_log;
    }
    else
    {
        // In MT mode just check that the manual calls don't break the run;
        // the warning is checked against the captured log output
        rm.BeamOn(2);
    }

    if (this->HasFatalFailure())
    {
        GTEST_SKIP() << "Skipping remaining tests since we've already failed";
    }

    CELER_LOG(status) << "Beam on (second run)";
    rm.BeamOn(1);

    // Check number of events
    int total_events{0};
    for (auto&& [sid, count] : num_local_events_)
    {
        total_events += count;
    }
    EXPECT_EQ(3, total_events);
}

//---------------------------------------------------------------------------//
// LAR SPHERE WITH OPTICAL
//---------------------------------------------------------------------------//
/*!
 * Test the LarSphere, offloading both EM tracks *and* optical photons.
 */
class LarSphereOptical : public LarSphere
{
  public:
    PhysicsInput make_physics_input() const override
    {
        auto result = LarSphere::make_physics_input();
        enable_optical_physics(result);
        return result;
    }

    PrimaryInput make_primary_input() const override
    {
        auto result = LarSphereIntegrationMixin::make_primary_input();

        result.shape = inp::PointDistribution{
            static_array_cast<double>(from_cm({0.1, 0.1, 0}))};
        result.primaries_per_event = 1;
        result.energy = inp::MonoenergeticDistribution{2};  // [MeV]
        return result;
    }

    SetupOptions make_setup_options() override;

    void EndOfRunAction(G4Run const* run) override;

    UPTrackAction make_tracking_action() override
    {
        auto result = std::make_unique<CounterTrackingAction>();
        {
            // Store the raw pointer in the tracking_ vector using a static
            // mutex
            std::scoped_lock lock{mutex_};
            tracking_.push_back(result.get());
        }
        return result;
    }

  private:
    std::vector<CounterTrackingAction*> tracking_;
    std::vector<real_type> detector_x_positions_;
    std::vector<real_type> step_lengths_;
    std::mutex mutex_;
};

//---------------------------------------------------------------------------//
/*!
 * Enable optical tracking.
 */
auto LarSphereOptical::make_setup_options() -> SetupOptions
{
    auto result = LarSphereIntegrationMixin::make_setup_options();

    result.optical = [] {
        OpticalSetupOptions opt;
        opt.capacity.tracks = 32768;
        opt.capacity.generators = 32768 * 8;
        opt.capacity.primaries = opt.capacity.generators;
        return opt;
    }();
    // Optical detector hit callback
    result.optical->detectors.callback
        = [this](Span<optical::DetectorHit const> hits) {
              std::scoped_lock lock{mutex_};
              detector_x_positions_.reserve(
                  detector_x_positions_.size() + hits.size());
              step_lengths_.reserve(step_lengths_.size() + hits.size());
              for (auto const& hit : hits)
              {
                  detector_x_positions_.push_back(hit.position[0]);
                  step_lengths_.push_back(hit.path_length);
              }
          };
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Test that the optical tracking loop completed correctly.
 *
 * - Generator counters show whether any photons are queued but not run
 * - Accumulated stats show whether the state has run some photons
 */
void LarSphereOptical::EndOfRunAction(G4Run const* run)
{
    auto& integration = detail::IntegrationSingleton::instance();
    if (integration.mode() == OffloadMode::enabled && !this->HasFatalFailure())
    {
        auto& local_transporter
            = dynamic_cast<LocalTransporter&>(integration.local_offload());
        auto const& shared_params = integration.shared_params();

        // Check that local/shared data is available before end of run
        EXPECT_EQ(is_running_events(), static_cast<bool>(local_transporter));
        EXPECT_TRUE(shared_params) << "Celeritas was not enabled";

        auto const& optical_collector
            = shared_params.problem_loaded().optical_collector;
        EXPECT_TRUE(optical_collector) << "optical offloading was not enabled";
        if (local_transporter && optical_collector)
        {
            // Use diagnostic methods to check counters
            auto const& accum_stats
                = optical_collector->optical_state(local_transporter.GetState())
                      .accum();
            CELER_LOG_LOCAL(info)
                << "Ran " << accum_stats.steps << " over "
                << accum_stats.step_iters << " step iterations from "
                << accum_stats.flushes << " flushes";
            EXPECT_GT(accum_stats.steps, 0);
            EXPECT_GT(accum_stats.step_iters, 0);
            EXPECT_GT(accum_stats.flushes, 0);
            EXPECT_GT(detector_x_positions_.size(), 0);
            EXPECT_GT(step_lengths_.size(), 0);
            auto& aux_state = local_transporter.GetState().aux();
            auto counts = optical_collector->sync_buffer_counts(aux_state);
            EXPECT_EQ(0, counts.buffer_size);  //!< Pending generators
            EXPECT_EQ(0, counts.num_pending);  //!< Photons pending generation
            EXPECT_GT(counts.num_generated, 0);  //!< Photons generated
        }
    }
    if (G4Threading::IsMasterThread())
    {
        std::size_t photons{0};
        std::size_t electrons{0};
        for (auto* tracking_action : tracking_)
        {
            photons += tracking_action->num_photons();
            electrons += tracking_action->num_electrons();
        }
        CELER_LOG(info) << "Geant4 tracked a total of " << photons
                        << " optical photons"
                        << " and " << electrons << " electrons";

        if (integration.mode() == OffloadMode::enabled)
        {
            EXPECT_EQ(0, photons);
            EXPECT_EQ(0, electrons);
        }
        else
        {
            EXPECT_GT(photons, 0);
            EXPECT_GT(electrons, 0);
        }
    }

    // Continue cleanup and other checks at end of run
    LarSphere::EndOfRunAction(run);
}

//---------------------------------------------------------------------------//
/*!
 * Check that the test runs.
 */
TEST_F(LarSphereOptical, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();
    CELER_LOG(status) << "Run two events";
    rm.BeamOn(2);
}

//---------------------------------------------------------------------------//
// OPNOVICE
//---------------------------------------------------------------------------//
/*!
 * Test the Op-Novice example, offloading optical photons.
 */
class OpNoviceOptical : public OpNoviceIntegrationMixin, public TMITestBase
{
  public:
    void EndOfRunAction(G4Run const* run) override;
    UPTrackAction make_tracking_action() override
    {
        auto result = std::make_unique<CounterTrackingAction>();
        {
            // Store the raw pointer in the tracking_ vector using a static
            // mutex
            std::scoped_lock lock{mutex_};
            tracking_.push_back(result.get());
        }
        return result;
    }

  private:
    std::vector<CounterTrackingAction*> tracking_;
};

//---------------------------------------------------------------------------//
/*!
 * Test that the optical tracking loop completed correctly.
 *
 * - Generator counters show whether any photons are queued but not run
 * - Accumulated stats show whether the state has run some photons
 */
void OpNoviceOptical::EndOfRunAction(G4Run const* run)
{
    auto& integration = detail::IntegrationSingleton::instance();
    if (integration.mode() == OffloadMode::enabled && !this->HasFatalFailure())
    {
        auto& local_transporter
            = dynamic_cast<LocalTransporter&>(integration.local_offload());
        auto const& shared_params = integration.shared_params();

        // Check that local/shared data is available before end of run
        EXPECT_EQ(is_running_events(), static_cast<bool>(local_transporter));
        EXPECT_TRUE(shared_params) << "Celeritas was not enabled";

        auto const& optical_collector
            = shared_params.problem_loaded().optical_collector;
        EXPECT_TRUE(optical_collector) << "optical offloading was not enabled";
        if (local_transporter && optical_collector)
        {
            // Use diagnostic methods to check counters
            auto const& accum_stats
                = optical_collector->optical_state(local_transporter.GetState())
                      .accum();
            CELER_LOG_LOCAL(info)
                << "Ran " << accum_stats.steps << " over "
                << accum_stats.step_iters << " step iterations from "
                << accum_stats.flushes << " flushes";
            EXPECT_GT(accum_stats.steps, 0);
            EXPECT_GT(accum_stats.step_iters, 0);
            EXPECT_GT(accum_stats.flushes, 0);

            auto& aux_state = local_transporter.GetState().aux();
            auto counts = optical_collector->sync_buffer_counts(aux_state);
            EXPECT_EQ(0, counts.buffer_size);  //!< Pending generators
            EXPECT_EQ(0, counts.num_pending);  //!< Photons pending generation
            EXPECT_GT(counts.num_generated, 0);  //!< Photons generated
        }
    }
    if (G4Threading::IsMasterThread())
    {
        std::size_t photons{0};
        std::size_t positrons{0};
        for (auto* tracking_action : tracking_)
        {
            photons += tracking_action->num_photons();
            positrons += tracking_action->num_positrons();
        }
        CELER_LOG(info) << "Geant4 tracked a total of " << photons
                        << " optical photons"
                        << " and " << positrons << " positrons";

        if (integration.mode() == OffloadMode::enabled)
        {
            EXPECT_EQ(0, photons);
            EXPECT_EQ(0, positrons);
        }
        else
        {
            EXPECT_GT(photons, 0);
            EXPECT_GT(positrons, 0);
        }
    }

    // Continue cleanup and other checks at end of run
    TMITestBase::EndOfRunAction(run);
}

//---------------------------------------------------------------------------//
/*!
 * Check that the OpNovice test run.
 */
TEST_F(OpNoviceOptical, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();
    CELER_LOG(status) << "Run two events";
    rm.BeamOn(10);
}

//---------------------------------------------------------------------------//
// OPTICAL SURFACES
//---------------------------------------------------------------------------//
/*!
 * Test the LarSphere, offloading both EM tracks *and* optical photons.
 */
class OpticalSurfaces : public TMITestBase
{
  public:
    std::string_view gdml_basename() const final { return "optical-surfaces"; }
    PhysicsInput make_physics_input() const override
    {
        auto result = TMITestBase::make_physics_input();
        enable_optical_physics(result);
        return result;
    }

    PrimaryInput make_primary_input() const override;
    SetupOptions make_setup_options() override;
    void EndOfRunAction(G4Run const* run) override;
};

//---------------------------------------------------------------------------//
/*!
 * Fire positrons through the liquid argon toward the detectors.
 */
auto OpticalSurfaces::make_primary_input() const -> PrimaryInput
{
    PrimaryInput result;
    result.pdg = {pdg::positron()};
    result.shape = inp::PointDistribution{
        static_array_cast<double>(from_cm({30, 0, 0}))};
    result.angle = inp::MonodirectionalDistribution{{-1, 0, 0}};
    result.energy = inp::MonoenergeticDistribution{100};  // [MeV]
    result.primaries_per_event = 1;
    result.num_events = 4;  // Overridden with BeamOn
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Enable optical tracking.
 */
auto OpticalSurfaces::make_setup_options() -> SetupOptions
{
    auto result = TMITestBase::make_setup_options();

    result.sd.enabled = false;
    result.optical = [] {
        OpticalSetupOptions opt;
        opt.capacity.tracks = 32768;
        opt.capacity.generators = 32768 * 8;
        opt.capacity.primaries = opt.capacity.generators;
        return opt;
    }();

    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Test that the optical tracking loop completed correctly.
 *
 * - Generator counters show whether any photons are queued but not run
 * - Accumulated stats show whether the state has run some photons
 */
void OpticalSurfaces::EndOfRunAction(G4Run const* run)
{
    auto& integration = detail::IntegrationSingleton::instance();
    if (integration.mode() == OffloadMode::enabled && !this->HasFatalFailure())
    {
        auto& local_transporter
            = dynamic_cast<LocalTransporter&>(integration.local_offload());
        auto const& shared_params = integration.shared_params();

        // Check that local/shared data is available before end of run
        EXPECT_EQ(is_running_events(), static_cast<bool>(local_transporter));
        EXPECT_TRUE(shared_params) << "Celeritas was not enabled";

        auto const& optical_collector
            = shared_params.problem_loaded().optical_collector;
        EXPECT_TRUE(optical_collector) << "optical offloading was not enabled";
        if (local_transporter && optical_collector)
        {
            int num_events = [this] {
                std::scoped_lock lock{mutex_};
                return num_local_events_[geant_stream()];
            }();

            // Use diagnostic methods to check counters
            auto const& accum_stats
                = optical_collector->optical_state(local_transporter.GetState())
                      .accum();
            CELER_LOG_LOCAL(info)
                << "Ran " << accum_stats.steps << " over "
                << accum_stats.step_iters << " step iterations from "
                << accum_stats.flushes << " flushes in " << num_events
                << " events";

            if (num_events > 0)
            {
                EXPECT_GT(accum_stats.steps, 0);
                EXPECT_GT(accum_stats.step_iters, 0);
                EXPECT_GT(accum_stats.flushes, 0);
            }

            auto& aux_state = local_transporter.GetState().aux();
            auto counts = optical_collector->sync_buffer_counts(aux_state);
            EXPECT_EQ(0, counts.buffer_size);  //!< Pending generators
            EXPECT_EQ(0, counts.num_pending);  //!< Photons pending generation
            EXPECT_GT(counts.num_generated, 0);  //!< Photons generated
        }
    }

    // Continue cleanup and other checks at end of run
    TMITestBase::EndOfRunAction(run);
}

//---------------------------------------------------------------------------//
/*!
 * Check that the test runs.
 */
TEST_F(OpticalSurfaces, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();
    CELER_LOG(status) << "Run two events";
    rm.BeamOn(2);
}

//---------------------------------------------------------------------------//
// TESTEM3
//---------------------------------------------------------------------------//
class TestEm3 : public TestEm3IntegrationMixin, public TMITestBase
{
};

/*!
 * Check that TestEm3 runs.
 */
TEST_F(TestEm3, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();

    if (this->HasFatalFailure())
    {
        GTEST_SKIP() << "Skipping remaining tests since we've already failed";
    }

    CELER_LOG(status) << "Beam on (first run)";
    rm.BeamOn(2);
}

/*!
 * Check cleanup after a fatal error during transport.
 */
TEST_F(TestEm3, max_step_iters_error)
{
    auto& rm = this->run_manager();

    auto opts = this->make_setup_options();
    opts.max_step_iters = 1;
    opts.auto_flush = 1;
    TMI::Instance().SetOptions(std::move(opts));

    check_runtime_errors_ = true;

    rm.Initialize();
    ASSERT_FALSE(this->HasFatalFailure());
    rm.BeamOn(1);

    static char const* const expected_exceptions[] = {
        "number of step iterations exceeded the allowed maximum (1)",
    };
    EXPECT_VEC_EQ(expected_exceptions, exceptions_);
    exceptions_.clear();
}

//---------------------------------------------------------------------------//
// TESTEM3 MUON DECAY
//---------------------------------------------------------------------------//
/*!
 * Offload low-energy muons that stop and decay at rest.
 */
class TestEm3MuDecay : public TestEm3
{
    using Base = TestEm3;

  protected:
    PhysicsInput make_physics_input() const override
    {
        auto result = Base::make_physics_input();
        result.muon.emplace();
        return result;
    }

    UPPhysicsList make_physics_list() const override
    {
        // The tracking manager constructor reads the offloaded particles as
        // soon as the physics list is given to the run manager, so the
        // options must be set first
        TMI::Instance().SetOptions(
            const_cast<TestEm3MuDecay*>(this)->make_setup_options());
        return Base::make_physics_list();
    }

    PrimaryInput make_primary_input() const override
    {
        auto result = Base::make_primary_input();
        result.pdg = {pdg::mu_plus(), pdg::mu_minus()};
        result.energy = inp::MonoenergeticDistribution{10};  // [MeV]
        result.primaries_per_event = 2;
        return result;
    }

    SetupOptions make_setup_options() override
    {
        auto result = Base::make_setup_options();
        // Offload muons in addition to EM particles
        result.offload_particles = SetupOptions::VecG4PD{
            G4Electron::Definition(),
            G4Positron::Definition(),
            G4Gamma::Definition(),
            G4MuonMinus::Definition(),
            G4MuonPlus::Definition(),
        };
        return result;
    }

    void EndOfRunAction(G4Run const* run) override
    {
        auto& integration = detail::IntegrationSingleton::instance();
        if (integration.mode() == OffloadMode::enabled)
        {
            // Problem setup built the decay process from the imported data
            auto const& physics
                = *integration.shared_params().Params()->physics();
            EXPECT_TRUE(physics.decay_process());
            EXPECT_EQ(1, physics.decay_channels().size());
            ++num_checked_;
        }
        Base::EndOfRunAction(run);
    }

    int num_checked_{0};
};

TEST_F(TestEm3MuDecay, run)
{
    // Options are set when the physics list is constructed
    auto& rm = this->run_manager();

    rm.Initialize();
    rm.BeamOn(2);
    EXPECT_EQ(1, num_checked_);
}

//---------------------------------------------------------------------------//
// SIMPLE CMS WITH ONLOADING
//---------------------------------------------------------------------------//
/*!
 * Return gamma-nuclear interactions to Geant4.
 *
 * Celeritas imports the gamma-nuclear cross sections only from the general
 * gamma process (Geant4 11.2 and later), which the default EM-only test
 * physics does not provide. Photons are fired outward from inside the lead EM
 * calorimeter, with an energy near the peak of the giant dipole resonance.
 */
class SimpleCmsOnload : public TMITestBase
{
  public:
    std::string_view gdml_basename() const final { return "simple-cms"; }

  protected:
    UPPhysicsList make_physics_list() const override
    {
        auto physics = std::make_unique<FTFP_BERT>(/* verbosity = */ 0);
        physics->RegisterPhysics(
            new TrackingManagerConstructor(&TMI::Instance()));
        return physics;
    }

    PrimaryInput make_primary_input() const override
    {
        PrimaryInput result;
        result.pdg = {pdg::gamma()};
        result.energy = inp::MonoenergeticDistribution{14};  // [MeV]
        result.shape = inp::PointDistribution{
            static_array_cast<double>(from_cm({130, 0, 0}))};
        result.angle = inp::MonodirectionalDistribution{{1, 0, 0}};
        result.num_events = 1;  // Overridden with BeamOn
        result.primaries_per_event = 500;
        return result;
    }

    SetupOptions make_setup_options() override
    {
        auto result = TMITestBase::make_setup_options();
        // Omit single scattering, as in the examples and celer-g4
        result.ignore_processes = {"CoulombScat"};
        result.onload = true;
        return result;
    }

    UPSensDet make_sens_det(std::string const& sd_name) override
    {
        return std::make_unique<SimpleSensitiveDetector>(sd_name);
    }
};

/*!
 * Check that tracks are onloaded and all of them are processed.
 */
TEST_F(SimpleCmsOnload, run)
{
    auto& rm = this->run_manager();
    TMI::Instance().SetOptions(this->make_setup_options());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();
    ASSERT_FALSE(this->HasFatalFailure());

    CELER_LOG(status) << "Beam on";
    ScopedLogStorer scoped_log{&self_logger(), LogLevel::info};
    rm.BeamOn(1);

    // The number of processed tracks is written when finalizing the run
    static std::regex const onloaded_regex{
        R"(returning (\d+) onloaded tracks)"};
    int num_onloaded{-1};
    for (std::string const& msg : scoped_log.messages())
    {
        std::smatch match;
        if (std::regex_search(msg, match, onloaded_regex))
        {
            num_onloaded = std::stoi(match[1].str());
        }
        // Printed if the step processor is destroyed with leftover steps
        EXPECT_EQ(std::string::npos, msg.find("unprocessed steps")) << msg;
    }
    EXPECT_GT(num_onloaded, 0) << "Onloaded tracks not found in logs:\n"
                               << scoped_log;
}

//---------------------------------------------------------------------------//
// WATERSPHERE
//---------------------------------------------------------------------------//
class WaterSphere : public WaterSphereIntegrationMixin, public TMITestBase
{
  public:
    void process_hit(G4Step const* s) override
    {
        auto* t = s->GetTrack();
        CELER_ASSERT(t);
        int const track_id = t->GetTrackID();
        int const parent_id = t->GetParentID();

        EXPECT_GE(track_id, 0);
        EXPECT_GE(parent_id, 0);

        // Celeritas counts the IDs of the tracks it creates down from INT_MAX
        // (see GeantTrackReconstruction::geant_track_id)
        constexpr int min_celeritas_id = std::numeric_limits<int>::max() / 2;
        if (track_id < min_celeritas_id)
        {
            // Geant4 numbers a parent before its secondaries
            EXPECT_LT(parent_id, track_id);
        }
        else
        {
            // A track created by Celeritas descends from the offloaded track
            // (Geant4 ID) or from a track Celeritas created before it
            EXPECT_TRUE(parent_id < min_celeritas_id || parent_id > track_id)
                << "track " << track_id << " has parent " << parent_id;
            ++num_celeritas_hits_;
        }
        ++num_hits_;
    }

    //! Exchange counter of hits from tracks created by Celeritas
    int exchange_celeritas_hit_count()
    {
        return num_celeritas_hits_.exchange(0);
    }

    //! Exchange hit counter
    int exchange_hit_count() { return num_hits_.exchange(0); }

  protected:
    std::atomic<int> num_hits_{0};
    std::atomic<int> num_celeritas_hits_{0};
};

/*!
 * Test that we can safely flush and restore primaries multiple times per event.
 */
TEST_F(WaterSphere, run_small_flush)
{
    auto& rm = this->run_manager();

    TMI::Instance().SetOptions([this] {
        auto opts = this->make_setup_options();
        opts.auto_flush = 16;
        return opts;
    }());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();

    ASSERT_FALSE(this->HasFatalFailure());

    CELER_LOG(status) << "Beam on";
    {
        ScopedLogStorer scoped_log_{&self_logger(), LogLevel::info};
        rm.BeamOn(1);

        auto has_msg = [](std::string const& msg) {
            static auto expected_msg
                = R"(from 8 flushes with 128 offloaded tracks over 1 events)";
            return msg.find(expected_msg) != std::string::npos;
        };
        auto const& messages = scoped_log_.messages();
        auto it = std::find_if(messages.begin(), messages.end(), has_msg);
        EXPECT_TRUE(it != messages.end())
            << "Expected message not found in logs:\n"
            << scoped_log_;

        auto num_hits = this->exchange_hit_count();
        EXPECT_GT(num_hits, 0);
        auto num_celeritas_hits = this->exchange_celeritas_hit_count();
        EXPECT_GT(num_celeritas_hits, 0);
        EXPECT_LT(num_celeritas_hits, num_hits);
    }

    if (this->HasFatalFailure())
    {
        GTEST_SKIP() << "Skipping remaining test since we've already failed";
    }

    rm.BeamOn(4);
    {
        auto num_hits = this->exchange_hit_count();
        EXPECT_GT(num_hits, 0);
        auto num_celeritas_hits = this->exchange_celeritas_hit_count();
        EXPECT_GT(num_celeritas_hits, 0);
        EXPECT_LT(num_celeritas_hits, num_hits);
    }
}

/*!
 * Test that primary batches can exceed the initial initializer capacity.
 */
TEST_F(WaterSphere, run_small_initializers)
{
    auto& rm = this->run_manager();

    TMI::Instance().SetOptions([this] {
        auto opts = this->make_setup_options();
        opts.initializer_capacity = 2;
        return opts;
    }());

    CELER_LOG(status) << "Run initialization";
    rm.Initialize();

    ASSERT_FALSE(this->HasFatalFailure());

    CELER_LOG(status) << "Beam on";
    {
        ScopedLogStorer scoped_log_{&self_logger(), LogLevel::info};
        rm.BeamOn(1);

        auto has_msg = [](std::string const& msg) {
            return msg.find("Growing track initializer buffer from 2 ")
                   != std::string::npos;
        };
        auto const& messages = scoped_log_.messages();
        EXPECT_TRUE(std::any_of(messages.begin(), messages.end(), has_msg))
            << "Expected message not found in logs:\n"
            << scoped_log_;
        auto num_hits = this->exchange_hit_count();
        EXPECT_GT(num_hits, 0);
        auto num_celeritas_hits = this->exchange_celeritas_hit_count();
        EXPECT_GT(num_celeritas_hits, 0);
        EXPECT_LT(num_celeritas_hits, num_hits);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace celeritas
