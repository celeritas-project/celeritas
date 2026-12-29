//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file geocel/UniqueVolumeToString.cc
//---------------------------------------------------------------------------//
#include "UniqueVolumeToString.hh"

#include <utility>

#include "corecel/Assert.hh"

#include "VolumeParams.hh"
#include "VolumePathFinder.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Construct with non-owning shared pointer.
 *
 * This convenience function is for the case when shared pointers are
 * unavailable (unit testing, non-persistent usage).
 */
UniqueVolumeToString UniqueVolumeToString::from_ref(VolumeParams const& vols)

{
    return UniqueVolumeToString{std::shared_ptr<VolumeParams const>{
        &vols, [](VolumeParams const*) {}}};
}

//---------------------------------------------------------------------------//
/*!
 * Construct with shared volume metadata.
 */
UniqueVolumeToString::UniqueVolumeToString(SPVolumeParams vols)
    : vols_(std::move(vols))
    , path_buffer_(vols_ ? vols_->num_volume_levels() : 0)
{
    CELER_EXPECT(vols_);
    CELER_VALIDATE(vols_->world_instance(),
                   << "volume params have no world instance");
    CELER_ASSERT(!path_buffer_.empty());

    // The path finder omits the world instance: pre-fill it at the front
    path_buffer_.front() = vols_->world_instance();
}

//---------------------------------------------------------------------------//
/*!
 * Unfold to a string.
 */
std::string UniqueVolumeToString::operator()(VolumeUniqueInstanceId uid)
{
    if (!uid)
    {
        return {};
    }

    // Find the volume, filling the buffer after the (pre-filled) world
    auto scratch = make_span(path_buffer_);
    VolumePathFinder find_path{vols_->host_ref(), scratch.subspan(1)};
    auto remaining = find_path(uid);

    // Print the world instance followed by all daughter instances
    auto const& labels = vols_->volume_instance_labels();
    std::ostringstream os;
    os << labels.at(path_buffer_.front());
    for (VolumeInstanceId vi : remaining)
    {
        CELER_ASSERT(vi);
        os << '/' << labels.at(vi);
    }
    return std::move(os).str();
}

}  // namespace celeritas
