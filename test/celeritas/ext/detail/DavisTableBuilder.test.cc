//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/DavisTableBuilder.test.cc
//---------------------------------------------------------------------------//
#include "celeritas/ext/detail/DavisTableBuilder.hh"

#include <cmath>
#include <vector>

#include "corecel/Constants.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/math/Turn.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//
/*!
 * Test fixture with a tiny synthetic table: 4 bins, 5 blocks per section, 3
 * pairs per block.
 *
 * Reflection block \c b has two valid pairs with azimuths 0.01 (b + 1) and
 * 0.02 (b + 1), and one padding pair. Transmission block \c b has one valid
 * pair with azimuth 0.01 (b + 1), one padding pair, and one placeholder pair
 * (0, pi/2).
 */
class DavisTableBuilderTest : public ::celeritas::test::Test
{
  protected:
    static constexpr size_type num_pairs = 3;
    static constexpr size_type num_bins = 4;
    static constexpr size_type num_blocks = 5;

    void SetUp() override { this->reset_data(); }

    void reset_data()
    {
        lut.assign(2 * num_blocks * num_pairs * 2, 0.f);
        refl.assign(num_bins, 0.5f);
        for (size_type b = 0; b < num_blocks; ++b)
        {
            float const az = 0.01f * static_cast<float>(b + 1);
            this->set_pair(b, 0, az, 0.5f);
            this->set_pair(b, 1, 2 * az, 0.6f);
            this->set_pair(num_blocks + b, 0, az, 2.5f);
            this->set_pair(num_blocks + b, 2, 0.f, placeholder());
        }
    }

    static float placeholder()
    {
        return static_cast<float>(constants::pi / 2);
    }

    static float turn(float az)
    {
        return native_value_to<Turn_t<float>>(az).value();
    }

    void set_pair(size_type block, size_type pair, float az, float polar)
    {
        lut[(block * num_pairs + pair) * 2] = az;
        lut[(block * num_pairs + pair) * 2 + 1] = polar;
    }

    void clear_block(size_type block)
    {
        for (size_type p = 0; p < num_pairs; ++p)
        {
            this->set_pair(block, p, 0.f, 0.f);
        }
    }

    void placeholder_block(size_type block)
    {
        for (size_type p = 0; p < num_pairs; ++p)
        {
            this->set_pair(block, p, 0.f, placeholder());
        }
    }

    DavisTableBuilder::Result build() const
    {
        return DavisTableBuilder{}(make_span(lut), make_span(refl), num_pairs);
    }

    std::vector<float> lut;
    std::vector<float> refl;
};

//---------------------------------------------------------------------------//
TEST_F(DavisTableBuilderTest, angle_bins)
{
    auto const result = this->build();
    auto const& table = result.table;
    EXPECT_TRUE(table);
    EXPECT_TRUE(result.reflectivity);
    EXPECT_TRUE(table.label.empty());
    for (auto const& grid :
         {table.incident_polar_grid, result.reflectivity.incident_polar_grid})
    {
        EXPECT_EQ(num_bins + 1, grid.num);
        EXPECT_EQ(0.0, grid.min.value());
        EXPECT_EQ(0.25, grid.max.value());
    }
    EXPECT_EQ(num_bins, result.reflectivity.reflectivity.size());
    EXPECT_EQ(num_bins, table.reflection.size());
    EXPECT_EQ(num_bins, table.transmission.size());
}

TEST_F(DavisTableBuilderTest, sizes_from_data)
{
    // Another layout: 2 bins, 2 pairs per block, 3 blocks per section
    std::vector<float> small_lut(2 * 3 * 2 * 2, 0.f);
    for (size_type b = 0; b < 6; ++b)
    {
        small_lut[b * 4] = 0.1f * static_cast<float>(b + 1);
        small_lut[b * 4 + 1] = (b < 3) ? 0.5f : 2.5f;
    }
    std::vector<float> small_refl{0.25f, 0.75f};
    auto const table
        = DavisTableBuilder{}(make_span(small_lut), make_span(small_refl), 2).table;
    EXPECT_EQ(3, table.incident_polar_grid.num);
    ASSERT_EQ(2, table.reflection.size());
    ASSERT_EQ(2, table.transmission.size());
    ASSERT_EQ(1, table.reflection[1].size());
    EXPECT_FLOAT_EQ(turn(0.1f), table.reflection[1][0].azimuth.value());
    ASSERT_EQ(1, table.transmission[1].size());
    EXPECT_FLOAT_EQ(turn(0.5f), table.transmission[1][0].azimuth.value());
    EXPECT_EQ(num_bins, this->build().table.reflection.size());
}

TEST_F(DavisTableBuilderTest, pairing)
{
    auto const table = this->build().table;

    // Bin zero holds no directions
    EXPECT_TRUE(table.reflection[0].empty());
    EXPECT_TRUE(table.transmission[0].empty());

    // Bin i: reflection from block i - 1, transmission from block i
    for (size_type i = 1; i < num_bins; ++i)
    {
        float const az = 0.01f * static_cast<float>(i);
        // Padding is removed: two reflection pairs and one transmission pair
        ASSERT_EQ(2, table.reflection[i].size()) << i;
        EXPECT_FLOAT_EQ(turn(az), table.reflection[i][0].azimuth.value()) << i;
        EXPECT_FLOAT_EQ(turn(2 * az), table.reflection[i][1].azimuth.value())
            << i;
        EXPECT_FLOAT_EQ(std::cos(0.5f), table.reflection[i][0].cos_polar);
        EXPECT_FLOAT_EQ(std::cos(0.6f), table.reflection[i][1].cos_polar);

        ASSERT_EQ(1, table.transmission[i].size()) << i;
        EXPECT_FLOAT_EQ(turn(az + 0.01f),
                        table.transmission[i][0].azimuth.value())
            << i;
        EXPECT_FLOAT_EQ(std::cos(2.5f), table.transmission[i][0].cos_polar);
        EXPECT_LT(table.transmission[i][0].cos_polar, 0);
    }
}

TEST_F(DavisTableBuilderTest, reflectivity)
{
    refl[0] = 1e-30f;
    refl[3] = 0.25f;
    refl[1] = 0.087875f;
    refl[2] = 0.1f;
    auto const reflectivity = this->build().reflectivity.reflectivity;
    // Geant4 stores floats and returns them as doubles: the values are the
    // float values (here from Python's struct round trip), not the decimals
    ASSERT_EQ(num_bins, reflectivity.size());
    EXPECT_EQ(1.0000000031710769e-30, reflectivity[0]);
    EXPECT_EQ(0.08787500113248825, reflectivity[1]);
    EXPECT_EQ(0.10000000149011612, reflectivity[2]);
    EXPECT_EQ(0.25, reflectivity[3]);
}

TEST_F(DavisTableBuilderTest, placeholder_transmission)
{
    // Reflectivity of one needs no transmitted direction
    this->placeholder_block(num_blocks + 2);
    refl[2] = 1.f;
    auto table = this->build().table;
    EXPECT_TRUE(table.transmission[2].empty());
    EXPECT_EQ(1, table.transmission[1].size());
    EXPECT_EQ(1, table.transmission[3].size());

    // Zero-only padding is also dropped
    this->clear_block(num_blocks + 3);
    refl[3] = 1.f;
    table = this->build().table;
    EXPECT_TRUE(table.transmission[3].empty());
}

TEST_F(DavisTableBuilderTest, no_transmission)
{
    for (size_type b = num_blocks; b < 2 * num_blocks; ++b)
    {
        this->clear_block(b);
    }
    auto table = this->build().table;
    EXPECT_TRUE(table);
    EXPECT_TRUE(table.transmission.empty());
    EXPECT_EQ(num_bins, table.reflection.size());

    // Placeholder-only transmission also means no transmission
    for (size_type b = num_blocks; b < 2 * num_blocks; ++b)
    {
        this->placeholder_block(b);
    }
    table = this->build().table;
    EXPECT_TRUE(table.transmission.empty());
}

TEST_F(DavisTableBuilderTest, invalid_input)
{
    // Reflectivity out of range
    refl[2] = 1.01f;
    EXPECT_THROW(this->build(), RuntimeError);
    refl[2] = -0.1f;
    EXPECT_THROW(this->build(), RuntimeError);
    this->reset_data();

    // Reflected direction below the surface, or exactly at it
    this->set_pair(1, 1, 0.3f, 2.0f);
    EXPECT_THROW(this->build(), RuntimeError);
    this->set_pair(1, 1, 0.3f, placeholder());
    EXPECT_THROW(this->build(), RuntimeError);
    this->reset_data();

    // Empty reflection block: bin 3 uses block 2
    this->clear_block(2);
    EXPECT_THROW(this->build(), RuntimeError);
    this->reset_data();

    // Reflectivity below one without a transmitted direction
    this->clear_block(num_blocks + 2);
    EXPECT_THROW(this->build(), RuntimeError);
    refl[2] = 1.f;
    EXPECT_NO_THROW(this->build());
    this->reset_data();

    // Wrong sizes
    auto const build = DavisTableBuilder{};
    std::vector<float> short_lut(lut.begin(), lut.end() - 2);
    EXPECT_THROW(build(make_span(short_lut), make_span(refl), num_pairs),
                 RuntimeError);
    EXPECT_THROW(build(make_span(lut), make_span(refl), num_pairs + 1),
                 RuntimeError);
    EXPECT_THROW(build(make_span(lut), make_span(refl), 0), RuntimeError);
    EXPECT_THROW(build(make_span(lut), {}, num_pairs), RuntimeError);
    EXPECT_THROW(build({}, make_span(refl), num_pairs), RuntimeError);
    // More bins than blocks
    std::vector<float> long_refl(num_blocks + 1, 0.5f);
    EXPECT_THROW(build(make_span(lut), make_span(long_refl), num_pairs),
                 RuntimeError);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
