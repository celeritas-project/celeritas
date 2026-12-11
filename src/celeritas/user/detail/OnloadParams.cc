//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/user/detail/OnloadParams.cc
//---------------------------------------------------------------------------//
#include "OnloadParams.hh"

#include <utility>

#include "corecel/Assert.hh"

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Construct with aux ID.
 *
 * Both gamma- and electro-nuclear onloading are currently enabled.
 * TODO: set from user input.
 */
OnloadParams::OnloadParams(AuxId aux_id) : aux_id_{aux_id}
{
    CELER_EXPECT(aux_id_);

    HostVal<OnloadParamsData> host_data;
    host_data.gamma_nuclear = true;
    host_data.electro_nuclear = true;
    mirror_ = ParamsDataStore<OnloadParamsData>{std::move(host_data)};

    CELER_ENSURE(mirror_);
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
