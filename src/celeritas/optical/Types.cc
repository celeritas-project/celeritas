//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/Types.cc
//---------------------------------------------------------------------------//
#include "Types.hh"

#include "corecel/io/EnumStringMapper.hh"

namespace celeritas
{
namespace optical
{
//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to the photon generating process.
 */
char const* to_cstring(GeneratorType value)
{
    static EnumStringMapper<GeneratorType> const to_cstring_impl{
        "cherenkov",
        "scintillation",
        "wls",
        "wls2",
    };
    return to_cstring_impl(value);
}

//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to an optical surface physics step.
 */
char const* to_cstring(SurfacePhysicsOrder step)
{
    static EnumStringMapper<SurfacePhysicsOrder> const to_cstring_impl{
        "roughness",
        "reflectivity",
        "interaction",
    };
    return to_cstring_impl(step);
}

//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to a UNIFIED reflection mode.
 */
char const* to_cstring(ReflectionMode mode)
{
    static EnumStringMapper<ReflectionMode> const to_cstring_impl{
        "specular spike",
        "specular lobe",
        "backscattering",
    };
    return to_cstring_impl(mode);
}

//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to a DAVIS surface finish.
 */
char const* to_cstring(DavisFinish value)
{
    static EnumStringMapper<DavisFinish> const to_cstring_impl{
        "rough",
        "rough_teflon",
        "rough_esr",
        "rough_esr_grease",
        "polished",
        "polished_teflon",
        "polished_esr",
        "polished_esr_grease",
        "detector",
    };
    return to_cstring_impl(value);
}

//---------------------------------------------------------------------------//
/*!
 * Get a string corresponding to the wavelength shifting time model selection.
 */
char const* to_cstring(WlsDistribution value)
{
    static EnumStringMapper<WlsDistribution> const to_cstring_impl{
        "delta",
        "exponential",
    };
    return to_cstring_impl(value);
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
