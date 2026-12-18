//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/SurfacePhysics.test.cc
//---------------------------------------------------------------------------//
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "corecel/cont/Array.hh"
#include "corecel/cont/EnumArray.hh"
#include "corecel/cont/VariantUtils.hh"
#include "corecel/data/StateDataStore.hh"
#include "celeritas/inp/OpticalPhysics.hh"
#include "celeritas/optical/Types.hh"
#include "celeritas/optical/surface/SurfacePhysicsParams.hh"
#include "celeritas/optical/surface/SurfacePhysicsTrackView.hh"

#include "OpticalMockTestBase.hh"
#include "celeritas_test.hh"

namespace celeritas
{
namespace optical
{

std::ostream& operator<<(std::ostream& out, LocalDirection const& d)
{
    switch (d)
    {
        case LocalDirection::forward:
            out << "forward";
            break;
        case LocalDirection::reverse:
            out << "reverse";
            break;
        default:
            CELER_ASSERT_UNREACHABLE();
    }
    return out;
}

namespace test
{
using namespace ::celeritas::test;

template<class T>
using SurfaceOrderArray = EnumArray<SurfacePhysicsOrder, T>;

auto constexpr forward = LocalDirection::forward;
auto constexpr reverse = LocalDirection::reverse;

//---------------------------------------------------------------------------//
// TEST HARNESS
//---------------------------------------------------------------------------//

template<class IdType, class... Args>
std::vector<IdType> as_id_vec(Args... args)
{
    return std::vector<IdType>{IdType(args)...};
}

struct SurfaceResult
{
    std::vector<OptMatId> materials{};
    std::vector<PhysSurfaceId> interfaces{};
    SurfaceOrderArray<std::vector<SurfaceModelId>> actions;
    SurfaceOrderArray<std::vector<SubModelId>> per_model_ids;
};

struct TraceResult
{
    std::vector<LocalPositionId> position{};

    SurfaceOrderArray<std::vector<SurfaceModelId>> models;
    SurfaceOrderArray<std::vector<SubModelId>> per_model_ids;
    SurfaceOrderArray<std::vector<OptMatId>> pre_material;
    SurfaceOrderArray<std::vector<OptMatId>> post_material;
};

TraceResult trace_directions(SurfacePhysicsTrackView& s_physics,
                             std::vector<LocalDirection> const& directions)
{
    TraceResult result;

    result.position.push_back(s_physics.traversal().pos());

    for (auto direction : directions)
    {
        s_physics.traversal().dir(direction);

        for (auto step : range(SurfacePhysicsOrder::size_))
        {
            auto surface_model = s_physics.interface(step);

            result.models[step].push_back(surface_model.surface_model_id());
            result.per_model_ids[step].push_back(
                surface_model.internal_surface_id());
            result.pre_material[step].push_back(s_physics.material());
            result.post_material[step].push_back(s_physics.next_material());
        }

        s_physics.traversal().cross_interface(direction);

        result.position.push_back(s_physics.traversal().pos());
    }

    return result;
}

class SurfacePhysicsTest : public OpticalMockTestBase
{
  protected:
    using SPConstSurfacePhysics = std::shared_ptr<SurfacePhysicsParams const>;

    void SetUp() override {}

    SPConstOpticalSurfacePhysics build_optical_surface_physics() override
    {
        using namespace celeritas::inp;
        using PSI = PhysSurfaceId;

        OpticalSurfacePhysics input;
        input.materials = {
            as_id_vec<OptMatId>(3, 1, 2),
            as_id_vec<OptMatId>(2),
            as_id_vec<OptMatId>(),
            as_id_vec<OptMatId>(),
        };

        input.roughness = RoughnessModels{
            {
                {PSI{0}, NoRoughness{}},
                {PSI{1}, NoRoughness{}},
                {PSI{6}, NoRoughness{}},
                {PSI{7}, NoRoughness{}},
            },
            {
                {PSI{2}, SmearRoughness{0.3}},
                {PSI{5}, SmearRoughness{0.7}},
            },
            {
                {PSI{3}, GaussianRoughness{0.07}},
                {PSI{4}, GaussianRoughness{0.13}},
            },
        };

        input.reflectivity = ReflectivityModels{
            {
                {PSI{0},
                 GridReflection{Grid{{0.0, 1.0}, {0.1, 0.3}},
                                Grid{{0.0, 1.0}, {0.0, 0.0}},
                                Grid{}}},
                {PSI{2},
                 GridReflection{Grid{{0.0, 1.0}, {0.4, 0.5}},
                                Grid{{0.0, 1.0}, {0.0, 0.0}},
                                Grid{}}},
                {PSI{5},
                 GridReflection{Grid{{0.0, 1.0}, {0.2, 0.9}},
                                Grid{{0.0, 1.0}, {0.0, 0.0}},
                                Grid{}}},
            },
            {
                {PSI{1}, FresnelReflection{}},
                {PSI{3}, FresnelReflection{}},
                {PSI{4}, FresnelReflection{}},
                {PSI{6}, FresnelReflection{}},
                {PSI{7}, FresnelReflection{}},
            },
            {},
        };

        input.interaction = InteractionModels{
            {
                {PSI{0}, {ReflectionForm::from_spike(), false}},
                {PSI{1}, {ReflectionForm::from_lambertian(), true}},
                {PSI{2}, {ReflectionForm::from_spike(), true}},
                {PSI{3}, {ReflectionForm::from_lobe(), false}},
                {PSI{4}, {ReflectionForm::from_lambertian(), false}},
                {PSI{5}, {ReflectionForm::from_lobe(), true}},
                {PSI{6}, {ReflectionForm::from_lobe(), false}},
                {PSI{7}, {ReflectionForm::from_spike(), false}},
            },
            {},
            {},
            {},
            {},
        };

        return std::make_shared<SurfacePhysicsParams const>(
            this->optical_action_reg().get(), input);
    }

    void initialize_states(TrackSlotId::size_type num_tracks)
    {
        surface_physics_state_
            = StateDataStore<SurfacePhysicsStateData, MemSpace::host>(
                num_tracks);
        CELER_ASSERT(surface_physics_state_.size() == num_tracks);
    }

    SurfacePhysicsTrackView surface_physics_view(TrackSlotId track)
    {
        return SurfacePhysicsTrackView(
            this->optical_surface_physics()->host_ref(),
            surface_physics_state_.ref(),
            track);
    }

  private:
    StateDataStore<SurfacePhysicsStateData, MemSpace::host>
        surface_physics_state_;
};

//---------------------------------------------------------------------------//
// Test initialization
TEST_F(SurfacePhysicsTest, init_params)
{
    auto params = this->optical_surface_physics();

    ASSERT_TRUE(params);

    // Check boundary actions
    EXPECT_EQ(ActionId{0}, params->init_boundary_action());
    EXPECT_EQ(ActionId{1}, params->surface_stepping_action());
    EXPECT_EQ(ActionId{2}, params->post_boundary_action());

    auto const& data = params->host_ref();
    EXPECT_TRUE(data);

    // Gather surface data
    std::vector<SurfaceResult> surfaces(data.surfaces.size());
    for (auto geo_surface : range(SurfaceId{data.surfaces.size()}))
    {
        auto const& surface_record = data.surfaces[geo_surface];
        EXPECT_TRUE(surface_record);

        auto& surface = surfaces[geo_surface.get()];

        // Add all interstitial materials
        for (auto i : range(surface_record.interstitial_mat_ids.size()))
        {
            surface.materials.push_back(
                data.opt_mat_ids[surface_record.interstitial_mat_ids[i]]);
        }

        for (auto i :
             range(LocalSurfaceId{surface_record.local_surface_ids.size()}))
        {
            auto phys_surface = surface_record.local_surface_ids[i];
            surface.interfaces.push_back(phys_surface);

            for (auto step : range(SurfacePhysicsOrder::size_))
            {
                surface.actions[step].push_back(
                    data.model_maps[step].surface_models[phys_surface]);
                surface.per_model_ids[step].push_back(
                    data.model_maps[step].internal_surface_ids[phys_surface]);
            }
        }
    }

    // Check surface data

    std::vector<SurfaceResult> expected{
        // Geometric Surface 0
        // A | D | B | C | B
        //   0   1   2   3
        {
            as_id_vec<OptMatId>(3, 1, 2),
            as_id_vec<PhysSurfaceId>(0, 1, 2, 3),
            {
                as_id_vec<SurfaceModelId>(0, 0, 1, 2),
                as_id_vec<SurfaceModelId>(0, 1, 0, 1),
                as_id_vec<SurfaceModelId>(0, 0, 0, 0),
            },
            {
                as_id_vec<SubModelId>(0, 1, 0, 0),
                as_id_vec<SubModelId>(0, 0, 1, 1),
                as_id_vec<SubModelId>(0, 1, 2, 3),
            },
        },
        // Geometric Surface 1
        // A | C | B
        //   4   5
        {
            as_id_vec<OptMatId>(2),
            as_id_vec<PhysSurfaceId>(4, 5),
            {
                as_id_vec<SurfaceModelId>(2, 1),
                as_id_vec<SurfaceModelId>(1, 0),
                as_id_vec<SurfaceModelId>(0, 0),
            },
            {
                as_id_vec<SubModelId>(1, 1),
                as_id_vec<SubModelId>(2, 2),
                as_id_vec<SubModelId>(4, 5),
            },
        },
        // Geometric Surface 2
        // A | B
        //   6
        {
            as_id_vec<OptMatId>(),
            as_id_vec<PhysSurfaceId>(6),
            {
                as_id_vec<SurfaceModelId>(0),
                as_id_vec<SurfaceModelId>(1),
                as_id_vec<SurfaceModelId>(0),
            },
            {
                as_id_vec<SubModelId>(2),
                as_id_vec<SubModelId>(3),
                as_id_vec<SubModelId>(6),
            },
        },
        // Geometric Surface 3 - default surface
        {
            std::vector<OptMatId>{},
            as_id_vec<PhysSurfaceId>(7),
            {
                as_id_vec<SurfaceModelId>(0),
                as_id_vec<SurfaceModelId>(1),
                as_id_vec<SurfaceModelId>(0),
            },
            {
                as_id_vec<SubModelId>(3),
                as_id_vec<SubModelId>(4),
                as_id_vec<SubModelId>(7),
            },
        },
    };

    ASSERT_EQ(expected.size(), surfaces.size());
    for (auto i : range(expected.size()))
    {
        auto const& actual_record = surfaces[i];
        auto const& expected_record = expected[i];

        EXPECT_VEC_EQ(expected_record.materials, actual_record.materials);
        EXPECT_VEC_EQ(expected_record.interfaces, actual_record.interfaces);
        for (auto step : range(SurfacePhysicsOrder::size_))
        {
            EXPECT_VEC_EQ(expected_record.actions[step],
                          actual_record.actions[step]);
            EXPECT_VEC_EQ(expected_record.per_model_ids[step],
                          actual_record.per_model_ids[step]);
        }
    }

    // Check surface model data

    SurfaceOrderArray<std::vector<std::string_view>> expected_model_names;
    expected_model_names[SurfacePhysicsOrder::roughness] = {
        "polished-roughness",
        "smear-roughness",
        "gaussian-roughness",
    };
    expected_model_names[SurfacePhysicsOrder::reflectivity] = {
        "grid-reflectivity",
        "fresnel-reflectivity",
    };
    expected_model_names[SurfacePhysicsOrder::interaction] = {
        "dielectric-interaction",
    };

    for (auto step : range(SurfacePhysicsOrder::size_))
    {
        std::vector<std::string_view> model_names;
        for (auto const& model : params->models(step))
        {
            model_names.push_back(model->label());
        }
        EXPECT_VEC_EQ(expected_model_names[step], model_names);
    }
}

//---------------------------------------------------------------------------//
// Check initialization of surface physics views
TEST_F(SurfacePhysicsTest, init_surface_physics_view)
{
    auto expected_surfaces = as_id_vec<SurfaceId>(0, 1, 2, 2, 0, 1, 0);
    std::vector<LocalDirection> expected_orientations{
        forward,
        forward,
        forward,
        reverse,
        reverse,
        reverse,
        forward,
    };
    std::vector<size_type> expected_num_local_mats{5, 3, 2, 2, 5, 3, 5};

    auto params = this->optical_surface_physics();
    this->initialize_states(expected_surfaces.size());

    // Initialize tracks
    for (auto track : range(expected_surfaces.size()))
    {
        this->surface_physics_view(TrackSlotId(track))
            = SurfacePhysicsTrackView::Initializer{expected_surfaces[track],
                                                   expected_orientations[track],
                                                   Real3{0, 0, -1},
                                                   OptMatId{0},
                                                   OptMatId{1}};
    }

    // Check initialization
    std::vector<SurfaceId> surfaces;
    std::vector<LocalDirection> orientations;
    std::vector<size_type> num_local_mats;
    for (auto track : range(TrackSlotId(expected_surfaces.size())))
    {
        auto s_physics = this->surface_physics_view(track);

        surfaces.push_back(s_physics.surface().surface());
        orientations.push_back(s_physics.surface().orientation());
        num_local_mats.push_back(s_physics.traversal().num_local_pos());

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_TRUE(s_physics.traversal().in_pre_volume());
        EXPECT_FALSE(s_physics.traversal().in_post_volume());
        EXPECT_EQ(0, s_physics.traversal().pos().get());
    }

    EXPECT_VEC_EQ(expected_surfaces, surfaces);
    EXPECT_VEC_EQ(expected_orientations, orientations);
    EXPECT_VEC_EQ(expected_num_local_mats, num_local_mats);

    // Check position in post-volume
    for (auto track : range(TrackSlotId(expected_surfaces.size())))
    {
        auto s_physics = this->surface_physics_view(track);
        s_physics.traversal().pos(
            LocalPositionId(s_physics.traversal().num_local_pos() - 1));

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_FALSE(s_physics.traversal().in_pre_volume());
        EXPECT_TRUE(s_physics.traversal().in_post_volume());
        EXPECT_EQ(expected_num_local_mats[track.get()] - 1,
                  s_physics.traversal().pos().get());
    }

    // Check some intermediate positions
    std::vector<LocalPositionId> expected_intermediate_positions{
        LocalPositionId{2},
        LocalPositionId{1},
        LocalPositionId{},
        LocalPositionId{},
        LocalPositionId{3},
        LocalPositionId{1},
        LocalPositionId{1},
    };

    for (auto track : range(TrackSlotId(expected_surfaces.size())))
    {
        if (auto pos = expected_intermediate_positions[track.get()])
        {
            auto s_physics = this->surface_physics_view(track);
            s_physics.traversal().pos(pos);

            EXPECT_TRUE(s_physics.is_crossing_boundary());
            EXPECT_FALSE(s_physics.traversal().in_pre_volume());
            EXPECT_FALSE(s_physics.traversal().in_post_volume());
            EXPECT_EQ(pos, s_physics.traversal().pos());
        }
    }

    // Check resetting tracks clears relevant state
    for (auto track : range(TrackSlotId(expected_surfaces.size())))
    {
        auto s_physics = this->surface_physics_view(track);
        s_physics.reset();

        EXPECT_FALSE(s_physics.is_crossing_boundary());
    }
}

//---------------------------------------------------------------------------//
// Check surface view traversing subsurface materials and interfaces
TEST_F(SurfacePhysicsTest, traverse_subsurface)
{
    auto params = this->optical_surface_physics();
    this->initialize_states(10);

    {
        // Geometric surface 2 (forward): A | B
        // Path: A -> B
        std::vector<LocalDirection> directions{
            forward,
        };

        auto s_physics = this->surface_physics_view(TrackSlotId{0});
        s_physics = SurfacePhysicsTrackView::Initializer{
            SurfaceId{2}, forward, Real3{0, 0, -1}, OptMatId{0}, OptMatId{1}};

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_TRUE(s_physics.traversal().in_pre_volume());
        EXPECT_FALSE(s_physics.traversal().in_post_volume());

        auto result = trace_directions(s_physics, directions);

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_FALSE(s_physics.traversal().in_pre_volume());
        EXPECT_TRUE(s_physics.traversal().in_post_volume());

        TraceResult expected{as_id_vec<LocalPositionId>(0, 1),
                             {
                                 as_id_vec<SurfaceModelId>(0),
                                 as_id_vec<SurfaceModelId>(1),
                                 as_id_vec<SurfaceModelId>(0),
                             },
                             {
                                 as_id_vec<SubModelId>(2),
                                 as_id_vec<SubModelId>(3),
                                 as_id_vec<SubModelId>(6),
                             },
                             {
                                 as_id_vec<OptMatId>(0),
                                 as_id_vec<OptMatId>(0),
                                 as_id_vec<OptMatId>(0),
                             },
                             {
                                 as_id_vec<OptMatId>(1),
                                 as_id_vec<OptMatId>(1),
                                 as_id_vec<OptMatId>(1),
                             }};

        EXPECT_VEC_EQ(expected.position, result.position);
        for (auto step : range(SurfacePhysicsOrder::size_))
        {
            EXPECT_VEC_EQ(expected.models[step], result.models[step]);
            EXPECT_VEC_EQ(expected.per_model_ids[step],
                          result.per_model_ids[step]);
            EXPECT_VEC_EQ(expected.pre_material[step],
                          result.pre_material[step]);
            EXPECT_VEC_EQ(expected.post_material[step],
                          result.post_material[step]);
        }
    }
    {
        // Geometric surface 2 (reverse): B | A
        // Path: B -> A
        std::vector<LocalDirection> directions{
            forward,
        };

        auto s_physics = this->surface_physics_view(TrackSlotId{1});
        s_physics = SurfacePhysicsTrackView::Initializer{
            SurfaceId{2}, reverse, Real3{0, 0, -1}, OptMatId{1}, OptMatId{0}};

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_TRUE(s_physics.traversal().in_pre_volume());
        EXPECT_FALSE(s_physics.traversal().in_post_volume());

        auto result = trace_directions(s_physics, directions);

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_FALSE(s_physics.traversal().in_pre_volume());
        EXPECT_TRUE(s_physics.traversal().in_post_volume());

        TraceResult expected{as_id_vec<LocalPositionId>(0, 1),
                             {
                                 as_id_vec<SurfaceModelId>(0),
                                 as_id_vec<SurfaceModelId>(1),
                                 as_id_vec<SurfaceModelId>(0),
                             },
                             {
                                 as_id_vec<SubModelId>(2),
                                 as_id_vec<SubModelId>(3),
                                 as_id_vec<SubModelId>(6),
                             },
                             {
                                 as_id_vec<OptMatId>(1),
                                 as_id_vec<OptMatId>(1),
                                 as_id_vec<OptMatId>(1),
                             },
                             {
                                 as_id_vec<OptMatId>(0),
                                 as_id_vec<OptMatId>(0),
                                 as_id_vec<OptMatId>(0),
                             }};

        EXPECT_VEC_EQ(expected.position, result.position);
        for (auto step : range(SurfacePhysicsOrder::size_))
        {
            EXPECT_VEC_EQ(expected.models[step], result.models[step]);
            EXPECT_VEC_EQ(expected.per_model_ids[step],
                          result.per_model_ids[step]);
            EXPECT_VEC_EQ(expected.pre_material[step],
                          result.pre_material[step]);
            EXPECT_VEC_EQ(expected.post_material[step],
                          result.post_material[step]);
        }
    }
    {
        // Geometric surface 0 (forward): A | D | B' | C | B
        // Path: A -> D -> B' -> D -> B' -> C -> B -> C -> B' -> D -> A
        std::vector<LocalDirection> directions{
            forward,
            forward,
            reverse,
            forward,
            forward,
            forward,
            reverse,
            reverse,
            reverse,
            reverse,
        };

        auto s_physics = this->surface_physics_view(TrackSlotId{2});
        s_physics = SurfacePhysicsTrackView::Initializer{
            SurfaceId{0}, forward, Real3{0, 0, -1}, OptMatId{0}, OptMatId{1}};

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_TRUE(s_physics.traversal().in_pre_volume());
        EXPECT_FALSE(s_physics.traversal().in_post_volume());

        auto result = trace_directions(s_physics, directions);

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_TRUE(s_physics.traversal().in_pre_volume());
        EXPECT_FALSE(s_physics.traversal().in_post_volume());

        TraceResult expected{
            as_id_vec<LocalPositionId>(0, 1, 2, 1, 2, 3, 4, 3, 2, 1, 0),
            {
                as_id_vec<SurfaceModelId>(0, 0, 0, 0, 1, 2, 2, 1, 0, 0),
                as_id_vec<SurfaceModelId>(0, 1, 1, 1, 0, 1, 1, 0, 1, 0),
                as_id_vec<SurfaceModelId>(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            },
            {
                as_id_vec<SubModelId>(0, 1, 1, 1, 0, 0, 0, 0, 1, 0),
                as_id_vec<SubModelId>(0, 0, 0, 0, 1, 1, 1, 1, 0, 0),
                as_id_vec<SubModelId>(0, 1, 1, 1, 2, 3, 3, 2, 1, 0),
            },
            {
                as_id_vec<OptMatId>(0, 3, 1, 3, 1, 2, 1, 2, 1, 3),
                as_id_vec<OptMatId>(0, 3, 1, 3, 1, 2, 1, 2, 1, 3),
                as_id_vec<OptMatId>(0, 3, 1, 3, 1, 2, 1, 2, 1, 3),
            },
            {
                as_id_vec<OptMatId>(3, 1, 3, 1, 2, 1, 2, 1, 3, 0),
                as_id_vec<OptMatId>(3, 1, 3, 1, 2, 1, 2, 1, 3, 0),
                as_id_vec<OptMatId>(3, 1, 3, 1, 2, 1, 2, 1, 3, 0),
            }};

        EXPECT_VEC_EQ(expected.position, result.position);
        for (auto step : range(SurfacePhysicsOrder::size_))
        {
            EXPECT_VEC_EQ(expected.models[step], result.models[step]);
            EXPECT_VEC_EQ(expected.per_model_ids[step],
                          result.per_model_ids[step]);
            EXPECT_VEC_EQ(expected.pre_material[step],
                          result.pre_material[step]);
            EXPECT_VEC_EQ(expected.post_material[step],
                          result.post_material[step]);
        }
    }
    {
        // Geometric surface 1 (reverse): B | C | A
        // Path: B -> C -> A -> C -> B -> C -> A
        std::vector<LocalDirection> directions{
            forward,
            forward,
            reverse,
            reverse,
            forward,
            forward,
        };

        auto s_physics = this->surface_physics_view(TrackSlotId{3});
        s_physics = SurfacePhysicsTrackView::Initializer{
            SurfaceId{1}, reverse, Real3{0, 0, -1}, OptMatId{1}, OptMatId{0}};

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_TRUE(s_physics.traversal().in_pre_volume());
        EXPECT_FALSE(s_physics.traversal().in_post_volume());

        auto result = trace_directions(s_physics, directions);

        EXPECT_TRUE(s_physics.is_crossing_boundary());
        EXPECT_FALSE(s_physics.traversal().in_pre_volume());
        EXPECT_TRUE(s_physics.traversal().in_post_volume());

        TraceResult expected{as_id_vec<LocalPositionId>(0, 1, 2, 1, 0, 1, 2),
                             {
                                 as_id_vec<SurfaceModelId>(1, 2, 2, 1, 1, 2),
                                 as_id_vec<SurfaceModelId>(0, 1, 1, 0, 0, 1),
                                 as_id_vec<SurfaceModelId>(0, 0, 0, 0, 0, 0),
                             },
                             {
                                 as_id_vec<SubModelId>(1, 1, 1, 1, 1, 1),
                                 as_id_vec<SubModelId>(2, 2, 2, 2, 2, 2),
                                 as_id_vec<SubModelId>(5, 4, 4, 5, 5, 4),
                             },
                             {
                                 as_id_vec<OptMatId>(1, 2, 0, 2, 1, 2),
                                 as_id_vec<OptMatId>(1, 2, 0, 2, 1, 2),
                                 as_id_vec<OptMatId>(1, 2, 0, 2, 1, 2),
                             },
                             {
                                 as_id_vec<OptMatId>(2, 0, 2, 1, 2, 0),
                                 as_id_vec<OptMatId>(2, 0, 2, 1, 2, 0),
                                 as_id_vec<OptMatId>(2, 0, 2, 1, 2, 0),
                             }};

        EXPECT_VEC_EQ(expected.position, result.position);
        for (auto step : range(SurfacePhysicsOrder::size_))
        {
            EXPECT_VEC_EQ(expected.models[step], result.models[step]);
            EXPECT_VEC_EQ(expected.per_model_ids[step],
                          result.per_model_ids[step]);
            EXPECT_VEC_EQ(expected.pre_material[step],
                          result.pre_material[step]);
            EXPECT_VEC_EQ(expected.post_material[step],
                          result.post_material[step]);
        }
    }
}

//---------------------------------------------------------------------------//
// Test track geometry to direction conversion
TEST_F(SurfacePhysicsTest, traversal_direction)
{
    [[maybe_unused]] auto params = this->optical_surface_physics();
    this->initialize_states(10);

    {
        auto s_physics = this->surface_physics_view(TrackSlotId{2});
        s_physics = SurfacePhysicsTrackView::Initializer{
            SurfaceId{1},
            forward,
            make_unit_vector(Real3{-1, 2, 3}),
            OptMatId{0},
            OptMatId{1}};

        std::vector<Real3> geo_directions{
            make_unit_vector(Real3{1, 0, 1}),
            make_unit_vector(Real3{-1, 2, 3}),
            make_unit_vector(Real3{-3, -4, -1}),
            make_unit_vector(Real3{1, 0, 0}),
        };

        std::vector<LocalDirection> directions;
        for (auto const& dir : geo_directions)
        {
            s_physics.update_traversal_direction(dir);
            directions.push_back(s_physics.traversal().dir());
        }

        std::vector<LocalDirection> expected_directions{
            reverse,
            reverse,
            forward,
            forward,
        };

        EXPECT_VEC_EQ(expected_directions, directions);
    }
    {
        auto s_physics = this->surface_physics_view(TrackSlotId{3});
        s_physics = SurfacePhysicsTrackView::Initializer{
            SurfaceId{2},
            reverse,
            make_unit_vector(Real3{1, 1, 1}),
            OptMatId{1},
            OptMatId{0}};

        std::vector<Real3> geo_directions{
            make_unit_vector(Real3{-1, -1, -1}),
            make_unit_vector(Real3{-1, 2, 3}),
            make_unit_vector(Real3{-3, -4, -1}),
            make_unit_vector(Real3{0, 0, 1}),
        };

        std::vector<LocalDirection> directions;
        for (auto const& dir : geo_directions)
        {
            s_physics.update_traversal_direction(dir);
            directions.push_back(s_physics.traversal().dir());
        }

        std::vector<LocalDirection> expected_directions{
            forward,
            reverse,
            forward,
            reverse,
        };

        EXPECT_VEC_EQ(expected_directions, directions);
    }
}

//---------------------------------------------------------------------------//
// Surface with a Davis grid reflectivity
class SurfacePhysicsDavisGridTest : public OpticalMockTestBase
{
  protected:
    void SetUp() override {}

    SPConstOpticalSurfacePhysics build_optical_surface_physics() override
    {
        using namespace celeritas::inp;
        PhysSurfaceId const surf{0};

        OpticalSurfacePhysics input;
        input.materials = {as_id_vec<OptMatId>()};
        input.roughness.polished.emplace(surf, NoRoughness{});

        DavisGridReflection refl;
        refl.reflectivity = {0.2, 0.7};
        input.reflectivity.davis_grid.emplace(surf, refl);

        if (trivial)
        {
            input.interaction.trivial.emplace(surf, *trivial);
        }
        else
        {
            input.interaction.dielectric.emplace(
                surf,
                DielectricInteraction{ReflectionForm::from_spike(), false});
        }
        return std::make_shared<SurfacePhysicsParams const>(
            this->optical_action_reg().get(), input);
    }

    //! Trivial interaction mode, or dielectric interaction if unset
    std::optional<TrivialInteractionMode> trivial;
};

TEST_F(SurfacePhysicsDavisGridTest, transmit_interaction)
{
    trivial = TrivialInteractionMode::transmit;
    EXPECT_TRUE(this->optical_surface_physics());
}

TEST_F(SurfacePhysicsDavisGridTest, absorb_interaction)
{
    trivial = TrivialInteractionMode::absorb;
    EXPECT_TRUE(this->optical_surface_physics());
}

TEST_F(SurfacePhysicsDavisGridTest, backscatter_interaction)
{
    trivial = TrivialInteractionMode::backscatter;
    try
    {
        this->optical_surface_physics();
        ADD_FAILURE() << "no error for a Davis grid with backscatter";
    }
    catch (RuntimeError const& e)
    {
        EXPECT_NE(std::string::npos,
                  std::string{e.what()}.find("trivial interaction that"))
            << e.what();
    }
}

TEST_F(SurfacePhysicsDavisGridTest, dielectric_interaction)
{
    try
    {
        this->optical_surface_physics();
        ADD_FAILURE() << "no error for a Davis grid with a dielectric";
    }
    catch (RuntimeError const& e)
    {
        EXPECT_NE(std::string::npos,
                  std::string{e.what()}.find("trivial interaction that"))
            << e.what();
    }
}

//---------------------------------------------------------------------------//
// Surface with a look-up table: the transmission data are used only if the
// reflectivity can refract
class SurfacePhysicsLookupTableTest : public OpticalMockTestBase
{
  protected:
    enum class Reflectivity
    {
        fresnel,
        grid,
        davis_grid
    };

    enum class Roughness
    {
        polished,
        smear,
        gaussian
    };

    void SetUp() override {}

    SPConstOpticalSurfacePhysics build_optical_surface_physics() override
    {
        using namespace celeritas::inp;
        PhysSurfaceId const surf{0};

        OpticalSurfacePhysics input;
        input.materials = {as_id_vec<OptMatId>()};
        switch (roughness)
        {
            case Roughness::polished:
                input.roughness.polished.emplace(surf, NoRoughness{});
                break;
            case Roughness::smear:
                input.roughness.smear.emplace(surf, SmearRoughness{0.1});
                break;
            case Roughness::gaussian:
                input.roughness.gaussian.emplace(surf, GaussianRoughness{0.1});
                break;
        }

        switch (reflectivity)
        {
            case Reflectivity::fresnel:
                input.reflectivity.fresnel.emplace(surf, FresnelReflection{});
                break;
            case Reflectivity::grid:
                input.reflectivity.grid.emplace(
                    surf,
                    GridReflection{Grid{{0.0, 1.0}, {0.1, 0.3}},
                                   Grid{{0.0, 1.0}, {0.0, 0.0}},
                                   Grid{}});
                break;
            case Reflectivity::davis_grid: {
                DavisGridReflection refl;
                refl.reflectivity = davis_values;
                input.reflectivity.davis_grid.emplace(surf, refl);
                break;
            }
        }

        SurfaceLookupTable table;
        table.label = "test_table";
        table.incident_polar_grid
            = {Turn_t<double>{grid_min}, Turn_t<double>{grid_max}, 3};
        using DirectionBin = SurfaceLookupTable::DirectionBin;
        table.reflection
            = {DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.08f}}},
               DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.1f}}}};
        if (transmission)
        {
            table.transmission
                = {DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.4f}}},
                   DirectionBin{{Turn_t<float>{0.f}, Turn_t<float>{0.45f}}}};
            if (empty_transmission_bin)
            {
                table.transmission[*empty_transmission_bin].clear();
            }
        }
        input.interaction.lookup_tables.push_back(std::move(table));
        input.interaction.lookup_table.emplace(
            surf, LookupTableInteraction{table_id});
        return std::make_shared<SurfacePhysicsParams const>(
            this->optical_action_reg().get(), input);
    }

    //! Building fails with an error that names surface 0 and has the text
    void expect_error(std::vector<std::string> const& texts)
    {
        try
        {
            this->optical_surface_physics();
            ADD_FAILURE() << "no error";
        }
        catch (RuntimeError const& e)
        {
            std::string const msg = e.what();
            EXPECT_NE(std::string::npos, msg.find("physics surface 0")) << msg;
            for (auto const& text : texts)
            {
                EXPECT_NE(std::string::npos, msg.find(text)) << msg;
            }
        }
    }

    //! Building fails with an error naming the surface and the table
    void expect_unused_transmission()
    {
        this->expect_error(
            {"test_table", "transmission data would never be used"});
    }

    Reflectivity reflectivity{Reflectivity::davis_grid};
    Roughness roughness{Roughness::polished};
    std::vector<double> davis_values{0.2, 0.7};
    std::optional<size_type> empty_transmission_bin;
    bool transmission{true};
    double grid_min{0};
    double grid_max{0.25};
    LookupTableId table_id{0};
};

TEST_F(SurfacePhysicsLookupTableTest, davis_with_transmission)
{
    // Transmission data need the Davis grid reflectivity
    EXPECT_TRUE(this->optical_surface_physics());
}

TEST_F(SurfacePhysicsLookupTableTest, fresnel_rejected)
{
    // A Fresnel reflectivity is rejected, here with transmission data
    reflectivity = Reflectivity::fresnel;
    this->expect_error({"Fresnel reflectivity"});
}

TEST_F(SurfacePhysicsLookupTableTest, fresnel_rejected_without_transmission)
{
    transmission = false;
    reflectivity = Reflectivity::fresnel;
    this->expect_error({"Fresnel reflectivity"});
}

TEST_F(SurfacePhysicsLookupTableTest, null_table)
{
    table_id = LookupTableId{};
    this->expect_error({"without a table"});
}

TEST_F(SurfacePhysicsLookupTableTest, table_out_of_range)
{
    table_id = LookupTableId{1};
    this->expect_error({"with table 1, but only 1 tables are given"});
}

TEST_F(SurfacePhysicsLookupTableTest, grid_without_transmission)
{
    transmission = false;
    reflectivity = Reflectivity::grid;
    EXPECT_TRUE(this->optical_surface_physics());
}

TEST_F(SurfacePhysicsLookupTableTest, grid_transmission_unused)
{
    reflectivity = Reflectivity::grid;
    this->expect_unused_transmission();
}

TEST_F(SurfacePhysicsLookupTableTest, smear_roughness_rejected)
{
    roughness = Roughness::smear;
    this->expect_error({"test_table", "smear or Gaussian roughness"});
}

TEST_F(SurfacePhysicsLookupTableTest, gaussian_roughness_rejected)
{
    roughness = Roughness::gaussian;
    this->expect_error({"test_table", "smear or Gaussian roughness"});
}

TEST_F(SurfacePhysicsLookupTableTest, empty_transmission_bin)
{
    // Bin 1 has no transmitted direction, but the reflectivity there is 0.7
    empty_transmission_bin = 1;
    this->expect_error({"test_table",
                        "empty transmission list in bin 1",
                        "Davis grid reflectivity of 0.7 in bin 1"});
}

TEST_F(SurfacePhysicsLookupTableTest, bin_count_differs)
{
    // The table has 2 bins and the reflectivity 4: the bins would differ
    davis_values = {0.2, 1.0, 0.9, 1.0};
    this->expect_error({"test_table",
                        "same number of bins as the Davis grid reflectivity "
                        "(4 bins)"});
}

TEST_F(SurfacePhysicsLookupTableTest, wide_grid_rejected)
{
    // A grid that starts below zero and ends above a quarter turn, as the
    // half-degree grid of an LBNL table does, is not accepted with
    // transmission lists
    grid_min = -0.0014;
    grid_max = 0.2514;
    this->expect_error({"test_table", "exactly 0 to a quarter turn"});
}

TEST_F(SurfacePhysicsLookupTableTest, grid_not_quarter_turn)
{
    // A grid that is only close to a quarter turn is not accepted
    grid_max = 0.2500001;
    this->expect_error({"test_table", "exactly 0 to a quarter turn"});
}

TEST_F(SurfacePhysicsLookupTableTest, empty_transmission_bin_reflected)
{
    // No photon refracts in a bin where the reflectivity is one
    empty_transmission_bin = 1;
    davis_values = {0.2, 1.0};
    EXPECT_TRUE(this->optical_surface_physics());
}

TEST_F(SurfacePhysicsLookupTableTest, no_transmission_data)
{
    // A table without any transmission data (detector) needs no direction
    transmission = false;
    EXPECT_TRUE(this->optical_surface_physics());
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace optical
}  // namespace celeritas
