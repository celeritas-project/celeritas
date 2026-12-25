//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/g4org/Transformer.test.cc
//---------------------------------------------------------------------------//
#include "orange/g4org/Transformer.hh"

#include <G4AffineTransform.hh>
#include <G4RotationMatrix.hh>
#include <G4ThreeVector.hh>

#include "corecel/math/ArrayUtils.hh"
#include "geocel/UnitUtils.hh"
#include "geocel/detail/LengthUnits.hh"
#include "orange/MatrixUtils.hh"
#include "orange/g4org/Scaler.hh"
#include "orange/transform/TransformIO.hh"

#include "celeritas_test.hh"

using celeritas::test::to_cm;

namespace celeritas
{
namespace g4org
{
namespace test
{
//---------------------------------------------------------------------------//
constexpr real_type mm{::celeritas::lengthunits::millimeter};

Real3 from_geant(G4ThreeVector const& tv)
{
    return static_array_cast<real_type>(to_array(tv));
}

G4ThreeVector to_geant(Real3 const& rv)
{
    return to_g4vector(static_array_cast<double>(rv));
}

class TransformerTest : public ::celeritas::test::Test
{
  protected:
    Scaler scale_;
};

TEST_F(TransformerTest, translation)
{
    Transformer transform{scale_};

    auto trans = transform(G4ThreeVector(1.0, 2.0, 3.0));
    EXPECT_VEC_SOFT_EQ((Real3{1 * mm, 2 * mm, 3 * mm}), trans.translation());
}

TEST_F(TransformerTest, affine_transform)
{
    // Daughter to parent: +x becomes +y
    Real3 const rot_axis = make_unit_vector(Real3{3, 4, 5});
    Turn const rot_turn{0.125};

    // Construct Geant4 matrix and transforms
    G4RotationMatrix g4mat(to_geant(rot_axis), native_value_from(rot_turn));
    G4AffineTransform g4tran{g4mat, G4ThreeVector(10.0, 20.0, 30.0)};

    // Parent-to-daughter
    auto g4tran_inv = g4tran.Inverse();

    // Construct Celeritas matrix
    auto const mat = make_rotation(rot_axis, rot_turn);
    // Check raw matrix conversion
    EXPECT_VEC_SOFT_EQ(mat[0], Real3(g4mat.xx(), g4mat.xy(), g4mat.xz()));
    EXPECT_VEC_SOFT_EQ(mat[1], Real3(g4mat.yx(), g4mat.yy(), g4mat.yz()));
    EXPECT_VEC_SOFT_EQ(mat[2], Real3(g4mat.zx(), g4mat.zy(), g4mat.zz()));
    EXPECT_VEC_SOFT_EQ(gemv(mat, Real3{1, 0, 0}),
                       from_geant(g4mat(G4ThreeVector(1, 0, 0))));

    // Expected Celeritas transform
    TransformationVal const tran(make_transpose(mat),
                                 Real3{10 * mm, 20 * mm, 30 * mm});
    EXPECT_VEC_SOFT_EQ(tran.translation(), scale_(g4tran.NetTranslation()));

    Transformer transform{scale_};
    {
        TransformationVal const actual = transform(g4tran);
        EXPECT_VEC_SOFT_EQ(flatten_transform(VariantTransform{tran}),
                           flatten_transform(VariantTransform{actual}));

        EXPECT_VEC_SOFT_EQ(
            from_geant(g4tran.TransformAxis(G4ThreeVector{1, 0, 0})),
            actual.rotate_up(Real3{1, 0, 0}));
        EXPECT_VEC_SOFT_EQ(
            from_geant(g4tran.TransformAxis(G4ThreeVector{0, 1, 0})),
            actual.rotate_up(Real3{0, 1, 0}));
        EXPECT_VEC_SOFT_EQ(
            from_geant(g4tran.TransformAxis(G4ThreeVector{0, 0, 1})),
            actual.rotate_up(Real3{0, 0, 1}));

        // Do local-to-global transform from mm.
        // See G4DisplacedSolid::DistanceToIn
        G4ThreeVector const g4daughter{100, 200, 300};

        EXPECT_VEC_SOFT_EQ(scale_(g4tran.TransformPoint(g4daughter)),
                           actual.transform_up(scale_(g4daughter)));
        EXPECT_VEC_SOFT_EQ(scale_(g4tran_inv.TransformPoint(g4daughter)),
                           actual.transform_down(scale_(g4daughter)));
        EXPECT_VEC_SOFT_EQ(
            from_geant(g4tran_inv.TransformAxis(G4ThreeVector{1, 0, 0})),
            actual.rotate_down(Real3{1, 0, 0}));
        EXPECT_VEC_SOFT_EQ(
            from_geant(g4tran_inv.TransformAxis(G4ThreeVector{0, 1, 0})),
            actual.rotate_down(Real3{0, 1, 0}));
        EXPECT_VEC_SOFT_EQ(
            from_geant(g4tran_inv.TransformAxis(G4ThreeVector{0, 0, 1})),
            actual.rotate_down(Real3{0, 0, 1}));
    }
}

TEST_F(TransformerTest, rotation_only)
{
    Real3 const rot_axis = make_unit_vector(Real3{3, 4, 5});
    G4RotationMatrix g4mat(to_geant(rot_axis), native_value_from(Turn{0.125}));
    auto const mat = make_rotation(rot_axis, Turn{0.125});

    Transformer transform{scale_};

    // Direct conversion
    RotationVal const rot = transform(g4mat);
    EXPECT_VEC_SOFT_EQ(mat[0], rot.rotation()[0]);
    EXPECT_VEC_SOFT_EQ(mat[1], rot.rotation()[1]);
    EXPECT_VEC_SOFT_EQ(mat[2], rot.rotation()[2]);

    // Dynamic conversion: zero translation gives a rotation
    {
        auto vt = transform.variant(G4ThreeVector{0, 0, 0}, &g4mat);
        ASSERT_TRUE(std::holds_alternative<RotationVal>(vt));
        EXPECT_EQ(rot, std::get<RotationVal>(vt));
    }
    {
        auto vt = transform.variant(G4ThreeVector{1, 0, 0}, &g4mat);
        EXPECT_TRUE(std::holds_alternative<TransformationVal>(vt));
    }
    {
        G4AffineTransform affine{g4mat, G4ThreeVector{0, 0, 0}};
        auto vt = transform.variant(affine);
        ASSERT_TRUE(std::holds_alternative<RotationVal>(vt));
        EXPECT_VEC_SOFT_EQ(
            from_geant(affine.TransformAxis(G4ThreeVector{1, 0, 0})),
            std::get<RotationVal>(vt).rotate_up(Real3{1, 0, 0}));
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace g4org
}  // namespace celeritas
