//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/detail/GeantSurfaceNames.cc
//---------------------------------------------------------------------------//
#include "GeantSurfaceNames.hh"

#include <unordered_map>
#include <G4OpticalSurface.hh>

using G4OSF = G4OpticalSurfaceFinish;

namespace celeritas
{
namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to the \c G4OpticalSurfaceFinish selection.
 */
char const* to_cstring(G4OpticalSurfaceFinish value)
{
#define GSPL_OSF_PAIR(ENUMVALUE) \
    { \
        G4OSF::ENUMVALUE, #ENUMVALUE \
    }

    static std::unordered_map<G4OSF, char const*> const names = {
        GSPL_OSF_PAIR(polished),
        GSPL_OSF_PAIR(polishedfrontpainted),
        GSPL_OSF_PAIR(polishedbackpainted),

        GSPL_OSF_PAIR(ground),
        GSPL_OSF_PAIR(groundfrontpainted),
        GSPL_OSF_PAIR(groundbackpainted),

        GSPL_OSF_PAIR(polishedlumirrorair),
        GSPL_OSF_PAIR(polishedlumirrorglue),
        GSPL_OSF_PAIR(polishedair),
        GSPL_OSF_PAIR(polishedteflonair),
        GSPL_OSF_PAIR(polishedtioair),
        GSPL_OSF_PAIR(polishedtyvekair),
        GSPL_OSF_PAIR(polishedvm2000air),
        GSPL_OSF_PAIR(polishedvm2000glue),

        GSPL_OSF_PAIR(etchedlumirrorair),
        GSPL_OSF_PAIR(etchedlumirrorglue),
        GSPL_OSF_PAIR(etchedair),
        GSPL_OSF_PAIR(etchedteflonair),
        GSPL_OSF_PAIR(etchedtioair),
        GSPL_OSF_PAIR(etchedtyvekair),
        GSPL_OSF_PAIR(etchedvm2000air),
        GSPL_OSF_PAIR(etchedvm2000glue),

        GSPL_OSF_PAIR(groundlumirrorair),
        GSPL_OSF_PAIR(groundlumirrorglue),
        GSPL_OSF_PAIR(groundair),
        GSPL_OSF_PAIR(groundteflonair),
        GSPL_OSF_PAIR(groundtioair),
        GSPL_OSF_PAIR(groundtyvekair),
        GSPL_OSF_PAIR(groundvm2000air),
        GSPL_OSF_PAIR(groundvm2000glue),

        GSPL_OSF_PAIR(Rough_LUT),
        GSPL_OSF_PAIR(RoughTeflon_LUT),
        GSPL_OSF_PAIR(RoughESR_LUT),
        GSPL_OSF_PAIR(RoughESRGrease_LUT),

        GSPL_OSF_PAIR(Polished_LUT),
        GSPL_OSF_PAIR(PolishedTeflon_LUT),
        GSPL_OSF_PAIR(PolishedESR_LUT),
        GSPL_OSF_PAIR(PolishedESRGrease_LUT),

        GSPL_OSF_PAIR(Detector_LUT),
    };

    if (auto iter = names.find(value); iter != names.end())
    {
        return names.find(value)->second;
    }
    return "UNKNOWN";

#undef GSPL_OSF_PAIR
}

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
