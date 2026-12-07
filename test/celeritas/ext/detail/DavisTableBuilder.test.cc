//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/detail/DavisTableBuilder.hh"

#include <vector>
#include <G4OpticalSurface.hh>

#include "corecel/math/Algorithms.hh"
#include "celeritas/Constants.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Test fixture with a tiny synthetic table of three pairs per block.
 *
 * Reflection block \c b has two valid pairs with azimuths 0.01 (b + 1) and
 * 0.02 (b + 1), and one padding pair. Transmission block \c b (file block
 * 91 + b) has one valid pair with azimuth 0.01 (b + 1), one padding pair, and
 * one placeholder pair (0, pi/2).
 */
class DavisTableBuilderTest : public ::celeritas::test::Test
{
  protected:
    static constexpr size_type pairs = 3;
    static constexpr size_type num_blocks = 182;

    void SetUp() override { this->reset_data(); }

    void reset_data()
    {
        lut.assign(num_blocks * pairs * 2, 0.f);
        refl.assign(91, 0.5f);
        for (size_type b = 0; b < 91; ++b)
        {
            float const az = 0.01f * static_cast<float>(b + 1);
            this->set_pair(b, 0, az, 0.5f);
            this->set_pair(b, 1, 2 * az, 0.6f);
            this->set_pair(91 + b, 0, az, 2.5f);
            this->set_pair(91 + b, 2, 0.f, placeholder());
        }
    }

    static float placeholder()
    {
        return static_cast<float>(constants::pi / 2);
    }

    void set_pair(size_type block, size_type pair, float az, float el)
    {
        lut[(block * pairs + pair) * 2] = az;
        lut[(block * pairs + pair) * 2 + 1] = el;
    }

    void clear_block(size_type block)
    {
        for (size_type p = 0; p < pairs; ++p)
        {
            this->set_pair(block, p, 0.f, 0.f);
        }
    }

    void placeholder_block(size_type block)
    {
        for (size_type p = 0; p < pairs; ++p)
        {
            this->set_pair(block, p, 0.f, placeholder());
        }
    }

    inp::SurfaceLookupTable build(G4OpticalSurfaceFinish finish) const
    {
        return DavisTableBuilder{DavisTableBuilder::default_num_angles,
                                 DavisTableBuilder::default_num_section_blocks,
                                 pairs}(
            finish, make_span(lut), make_span(refl));
    }

    std::vector<float> lut;
    std::vector<float> refl;
};

//---------------------------------------------------------------------------//
TEST_F(DavisTableBuilderTest, block_shift)
{
    EXPECT_EQ(
        1,
        DavisTableBuilder::block_shift(G4OpticalSurfaceFinish::Polished_LUT));
    EXPECT_EQ(1,
              DavisTableBuilder::block_shift(
                  G4OpticalSurfaceFinish::PolishedTeflon_LUT));
    EXPECT_EQ(1,
              DavisTableBuilder::block_shift(
                  G4OpticalSurfaceFinish::PolishedESR_LUT));
    EXPECT_EQ(1,
              DavisTableBuilder::block_shift(
                  G4OpticalSurfaceFinish::PolishedESRGrease_LUT));
    EXPECT_EQ(
        1,
        DavisTableBuilder::block_shift(G4OpticalSurfaceFinish::RoughESR_LUT));
    EXPECT_EQ(1,
              DavisTableBuilder::block_shift(
                  G4OpticalSurfaceFinish::RoughESRGrease_LUT));
    EXPECT_EQ(
        0, DavisTableBuilder::block_shift(G4OpticalSurfaceFinish::Rough_LUT));
    EXPECT_EQ(0,
              DavisTableBuilder::block_shift(
                  G4OpticalSurfaceFinish::RoughTeflon_LUT));
    EXPECT_EQ(
        0,
        DavisTableBuilder::block_shift(G4OpticalSurfaceFinish::Detector_LUT));
}

TEST_F(DavisTableBuilderTest, angle_bins)
{
    auto table = this->build(G4OpticalSurfaceFinish::Detector_LUT);
    EXPECT_TRUE(table.label.empty());
    auto const& grid = table.incident_polar_grid;
    EXPECT_EQ(91, grid.size);
    EXPECT_EQ(90, grid.num_bins());
    EXPECT_EQ(0.0, grid.bounds[Bound::lo].value());
    EXPECT_EQ(0.25, grid.bounds[Bound::hi].value());
    EXPECT_EQ(grid.num_bins(), table.reflectivity.size());
}

TEST_F(DavisTableBuilderTest, layout)
{
    DavisTableBuilder default_builder;
    EXPECT_EQ(90, default_builder.num_angles());
    EXPECT_EQ(2 * 91 * 2 * 20000, default_builder.lut_size());
    DavisTableBuilder small{90, 91, pairs};
    EXPECT_EQ(num_blocks * pairs * 2, small.lut_size());
    EXPECT_THROW(DavisTableBuilder(0, 91, 3), RuntimeError);
    EXPECT_THROW(DavisTableBuilder(90, 90, 3), RuntimeError);
    EXPECT_THROW(DavisTableBuilder(90, 91, 0), RuntimeError);
}

TEST_F(DavisTableBuilderTest, decimal_rounding)
{
    // Floats are stored as the double nearest their shortest decimal
    this->set_pair(0, 0, 0.123457f, 0.5f);
    this->set_pair(0, 1, 1.234567f, 0.25f);
    refl[0] = 0.087875f;
    auto table = this->build(G4OpticalSurfaceFinish::Rough_LUT);
    EXPECT_EQ(0.123457, table.reflection[0][0][0]);
    EXPECT_EQ(0.5, table.reflection[0][0][1]);
    EXPECT_EQ(1.234567, table.reflection[0][1][0]);
    EXPECT_EQ(0.25, table.reflection[0][1][1]);
    EXPECT_EQ(0.087875, table.reflectivity[0]);

    // The double converts back to the original float
    EXPECT_EQ(0.123457f, static_cast<float>(table.reflection[0][0][0]));
    EXPECT_EQ(1.234567f, static_cast<float>(table.reflection[0][1][0]));
}

TEST_F(DavisTableBuilderTest, decimal_rounding_small)
{
    // Values below the fast path's decimal-shift limit use the general path
    refl[0] = 1e-30f;
    auto table = this->build(G4OpticalSurfaceFinish::Rough_LUT);
    EXPECT_EQ(1e-30, table.reflectivity[0]);
}

TEST_F(DavisTableBuilderTest, invalid_finish)
{
    EXPECT_THROW(
        DavisTableBuilder::block_shift(G4OpticalSurfaceFinish::polished),
        RuntimeError);
    EXPECT_THROW(this->build(G4OpticalSurfaceFinish::ground), RuntimeError);
}

TEST_F(DavisTableBuilderTest, shifted)
{
    refl[3] = 0.25f;
    auto table = this->build(G4OpticalSurfaceFinish::Polished_LUT);
    ASSERT_EQ(90, table.reflectivity.size());
    ASSERT_EQ(90, table.reflection.size());
    ASSERT_EQ(90, table.transmission.size());
    EXPECT_TRUE(table);
    EXPECT_TRUE(table.has_transmission());
    EXPECT_SOFT_EQ(0.5, table.reflectivity[0]);
    EXPECT_SOFT_EQ(0.25, table.reflectivity[3]);

    // Padding removed: two reflection pairs and one transmission pair
    for (size_type i = 0; i < 90; ++i)
    {
        EXPECT_EQ(2, table.reflection[i].size()) << i;
        EXPECT_EQ(1, table.transmission[i].size()) << i;
    }

    // Entry i uses block i + 1, except entry 87 which uses block 89
    EXPECT_SOFT_NEAR(0.02, table.reflection[0][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.04, table.reflection[0][1][0], 1e-6);
    EXPECT_SOFT_NEAR(0.5, table.reflection[0][0][1], 1e-6);
    EXPECT_SOFT_NEAR(0.6, table.reflection[0][1][1], 1e-6);
    EXPECT_SOFT_NEAR(0.04, table.reflection[2][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.88, table.reflection[86][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.90, table.reflection[87][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.90, table.reflection[88][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.91, table.reflection[89][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.02, table.transmission[0][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.90, table.transmission[87][0][0], 1e-6);
    EXPECT_SOFT_NEAR(2.5, table.transmission[87][0][1], 1e-6);
}

TEST_F(DavisTableBuilderTest, unshifted)
{
    auto table = this->build(G4OpticalSurfaceFinish::Rough_LUT);
    ASSERT_EQ(90, table.reflection.size());
    ASSERT_EQ(90, table.transmission.size());
    EXPECT_SOFT_NEAR(0.01, table.reflection[0][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.88, table.reflection[87][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.90, table.reflection[89][0][0], 1e-6);
    EXPECT_SOFT_NEAR(0.88, table.transmission[87][0][0], 1e-6);
}

TEST_F(DavisTableBuilderTest, placeholder_transmission)
{
    // Entries 5 and 6 (blocks 5, 6 with no shift) have only placeholders
    this->placeholder_block(91 + 5);
    this->placeholder_block(91 + 6);
    auto table = this->build(G4OpticalSurfaceFinish::Rough_LUT);
    ASSERT_EQ(90, table.transmission.size());
    EXPECT_EQ(1, table.transmission[5].size());
    EXPECT_EQ(table.transmission[4], table.transmission[5]);
    EXPECT_EQ(table.transmission[4], table.transmission[6]);
    EXPECT_NE(table.transmission[4], table.transmission[7]);

    // A transmission block with all-zero padding is also empty
    this->clear_block(91 + 8);
    table = this->build(G4OpticalSurfaceFinish::Rough_LUT);
    EXPECT_EQ(table.transmission[7], table.transmission[8]);
}

TEST_F(DavisTableBuilderTest, no_transmission)
{
    for (size_type b = 91; b < num_blocks; ++b)
    {
        this->clear_block(b);
    }
    auto table = this->build(G4OpticalSurfaceFinish::Detector_LUT);
    EXPECT_TRUE(table);
    EXPECT_FALSE(table.has_transmission());
    EXPECT_TRUE(table.transmission.empty());
    EXPECT_EQ(90, table.reflection.size());

    // Placeholder-only transmission also means no transmission
    for (size_type b = 91; b < num_blocks; ++b)
    {
        this->placeholder_block(b);
    }
    table = this->build(G4OpticalSurfaceFinish::Detector_LUT);
    EXPECT_TRUE(table.transmission.empty());
}

TEST_F(DavisTableBuilderTest, leading_empty_transmission)
{
    // Leading empty transmission with later data
    this->clear_block(91 + 0);
    EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Rough_LUT), RuntimeError);
    // ... but the shifted finishes skip block 0
    EXPECT_NO_THROW(this->build(G4OpticalSurfaceFinish::Polished_LUT));
}

TEST_F(DavisTableBuilderTest, invalid_input)
{
    // Reflectivity out of range
    {
        auto saved = refl;
        refl[10] = 1.01f;
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Polished_LUT),
                     RuntimeError);
        refl = saved;
        refl[10] = -0.1f;
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Polished_LUT),
                     RuntimeError);
    }
    this->reset_data();
    // Reflected direction below the surface
    {
        this->set_pair(4, 1, 0.3f, 2.0f);
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Rough_LUT),
                     RuntimeError);
        // Elevation of exactly 90 degrees is also invalid
        this->set_pair(4, 1, 0.3f, static_cast<float>(constants::pi / 2));
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Rough_LUT),
                     RuntimeError);
    }
    this->reset_data();
    // Empty reflection block
    {
        this->clear_block(7);
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Rough_LUT),
                     RuntimeError);
        // Block 7 is used by entry 6 when polished
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Polished_LUT),
                     RuntimeError);
    }
    this->reset_data();
    // Unused block is not checked: block 88 is skipped when shifted
    {
        this->clear_block(88);
        EXPECT_NO_THROW(this->build(G4OpticalSurfaceFinish::Polished_LUT));
        EXPECT_THROW(this->build(G4OpticalSurfaceFinish::Rough_LUT),
                     RuntimeError);
    }
    this->reset_data();
    // Wrong sizes
    {
        std::vector<float> short_lut(lut.begin(), lut.end() - 2);
        DavisTableBuilder build{DavisTableBuilder::default_num_angles,
                                DavisTableBuilder::default_num_section_blocks,
                                pairs};
        EXPECT_THROW(build(G4OpticalSurfaceFinish::Rough_LUT,
                           make_span(short_lut),
                           make_span(refl)),
                     RuntimeError);
        std::vector<float> short_refl(89, 0.5f);
        EXPECT_THROW(build(G4OpticalSurfaceFinish::Rough_LUT,
                           make_span(lut),
                           make_span(short_refl)),
                     RuntimeError);
        DavisTableBuilder wrong_size{
            DavisTableBuilder::default_num_angles,
            DavisTableBuilder::default_num_section_blocks,
            pairs + 1};
        EXPECT_THROW(wrong_size(G4OpticalSurfaceFinish::Rough_LUT,
                                make_span(lut),
                                make_span(refl)),
                     RuntimeError);
    }
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
