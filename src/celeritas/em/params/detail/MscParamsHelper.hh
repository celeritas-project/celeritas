//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/em/params/detail/MscParamsHelper.hh
//---------------------------------------------------------------------------//
#pragma once

#include <vector>

#include "corecel/Types.hh"
#include "corecel/data/Collection.hh"
#include "celeritas/Quantities.hh"
#include "celeritas/em/data/CommonCoulombData.hh"
#include "celeritas/io/ImportModel.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
class ParticleParams;
struct UniformGridRecord;

namespace detail
{
//---------------------------------------------------------------------------//
/*!
 * Helper class for constructing multiple scattering params.
 */
class MscParamsHelper
{
  public:
    //!@{
    //! \name Type aliases
    using VecImportMscModel = std::vector<ImportMscModel>;
    using IndexValues
        = Collection<MscParticleId, Ownership::value, MemSpace::host, ParticleId>;
    using XsValues
        = Collection<UniformGridRecord, Ownership::value, MemSpace::host>;
    using Values = Collection<real_type, Ownership::value, MemSpace::host>;
    using EnergyLimitValues
        = Collection<MscEnergyLimits, Ownership::value, MemSpace::host, MscParticleId>;
    //!@}

    MscParamsHelper(
        ParticleParams const&, VecImportMscModel const&, ImportModelClass);

    void build_ids(CoulombIds*, IndexValues*) const;
    void build_xs(XsValues*, Values*) const;
    void build_energy_limits(EnergyLimitValues&) const;
    std::vector<ParticleId> const& particle_ids() const { return par_ids_; }

  private:
    //// DATA ////

    ParticleParams const& particles_;
    ImportModelClass model_class_;
    std::vector<MscParticleId> pid_to_xs_;
    std::vector<ParticleId> par_ids_;
    std::vector<ImportPhysicsTable const*> xs_tables_;
};

//---------------------------------------------------------------------------//
}  // namespace detail
}  // namespace celeritas
