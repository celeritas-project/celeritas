//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/g4org/ProtoConstructor.hh
//---------------------------------------------------------------------------//
#pragma once

#include <memory>
#include <unordered_map>
#include <unordered_set>

#include "orange/inp/Import.hh"
#include "orange/orangeinp/ObjectInterface.hh"
#include "orange/orangeinp/UnitProto.hh"
#include "orange/transform/Rotation.hh"
#include "orange/transform/Transformation.hh"

#include "Volume.hh"

namespace celeritas
{
class GeantGeoParams;
class VolumeParams;

namespace g4org
{
//---------------------------------------------------------------------------//
/*!
 * Recursively build ORANGE proto-universes from a \c LogicalVolume .
 *
 * The input to this function is the output of \c LogicalVolumeConverter . This
 * class is responsible for "placing" the converted \c PhysicalVolume by
 * transforming its children. Depending on heuristics, the children are
 * directly inserted into a \c UnitProto as volumes (specifically, the logical
 * volume becomes a \c UnitProto::MaterialInput), or a \c LogicalVolume is
 * turned into a \em new \c UnitProto that can be used in multiple locations.
 *
 * Both "material" entries and "daughter" entries are labeled with the
 * corresponding \c VolumeInstanceId. Multiple levels of volumes in the
 * geometry hierarchy can be expanded into a single proto, so the \c
 * local_parent field is set for every "material" entry created: the enclosing
 * material entry ID normally, or an empty material entry if the volume is
 * placed directly in the "background".
 *
 * If a logical volume is listed in \c OrangeGeoFromGeant::universe_alignment ,
 * it is constructed in a frame rotated by the given matrix so that its
 * daughters are axis-aligned (to improve acceleration performance). This is
 * done by applying the rotation to the local volume's boundary and all
 * daughters, and applying the inverse rotation to its placement in its parent
 * parent. Note that this operation does not change the physical geometry, only
 * how it is represented computationally.
 *
 * Volumes can also be aligned automatically. If a volume has at least \c
 * align_daughter_threshold daughters, and at least the fraction \c
 * align_daughter_fraction of them have the same rotation (and that rotation is
 * not already axis-aligned) the inverse of that rotation is then used for
 * alignment. Explicit entries in \c universe_alignment take precedence.
 */
class ProtoConstructor
{
    using UnitProto = orangeinp::UnitProto;

  public:
    //!@{
    //! \name Type aliases
    using SPConstObject = std::shared_ptr<orangeinp::ObjectInterface const>;
    using ObjLv = std::pair<SPConstObject, LogicalVolume const*>;
    using SPUnitProto = std::shared_ptr<UnitProto>;
    using Input = inp::OrangeGeoFromGeant;
    //!@}

  public:
    // Construct with volume parameters and options
    ProtoConstructor(VolumeParams const& vols, Input const& options);

    // Construct a proto from the world volume
    SPUnitProto operator()(LogicalVolume const&);

  private:
    //// TYPES ////

    using MaterialInputId = orangeinp::UnitProto::MaterialInputId;

    //! Data for aligning universes such that daughters are axis-aligned
    struct Alignment
    {
        //! Rotation that makes a volume's daughters axis-aligned
        RotationVal rotation;
        //! Inverse of the rotation, applied to each placement
        RotationVal inverse;
    };

    //// DATA ////

    VolumeParams const& volumes_;
    std::unordered_map<LogicalVolume const*, SPUnitProto> protos_;
    //! Volumes that have been checked and are not aligned
    std::unordered_set<VolumeId> not_aligned_;
    //! Explicit or automatically detected alignments
    std::unordered_map<VolumeId, Alignment> alignment_;
    int depth_{0};
    Input const& opts_;

    //// HELPER FUNCTIONS ////

    // Get the alignment for an LV (if applicable), calculating it on first use
    Alignment const* cached_alignment(LogicalVolume const&);

    // Find a rotation shared by the majority of an LV's daughters
    std::optional<SquareMatrixReal3> find_common_rotation(
        LogicalVolume const&) const;

    // Whether we should inline a volume based on its pv's transform
    bool can_inline_transform(VariantTransform const&) const;

    // Place a physical volume into the given unconstructed proto
    void place_pv(VariantTransform const& parent_transform,
                  PhysicalVolume const& pv,
                  MaterialInputId local_parent,
                  UnitProto::Input* proto);

    SPConstObject make_explicit_background(LogicalVolume const& lv,
                                           VariantTransform const& transform);

    //! Number of daughters above which we use a "fill" material
    CELER_FORCEINLINE size_type fill_daughter_threshold()
    {
        return opts_.explicit_interior_threshold;
    }
};

//---------------------------------------------------------------------------//
}  // namespace g4org
}  // namespace celeritas
