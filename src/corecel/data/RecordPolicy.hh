//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/RecordPolicy.hh
//! \sa doc/implementation/data-model/opaque-id-records.rst
//! \sa \ref record_examples
//---------------------------------------------------------------------------//
#pragma once

#include <type_traits>

#include "corecel/Macros.hh"
#include "corecel/Types.hh"

#include "Ldg.hh"

namespace celeritas
{
template<class R>
class ConstRefPolicy;

//---------------------------------------------------------------------------//
/*!
 * \page record_examples Records and policies: examples
 *
 * This internal page collects examples of records and of record policies.
 * See \rstref{the records documentation,api_records} for the rules for
 * writing records and for the policy classes.
 *
 * \section records_survey Survey of records
 *
 * Flat records hold only values and IDs:
 * - \c celeritas::optical::WlsMaterialRecord : two real numbers, per material
 * - \c celeritas::UniformRealDistributionRecord ,
 *   \c celeritas::NormalDistributionRecord ,
 *   \c celeritas::UniformBoxDistributionRecord : parameters for a sampling
 *   distribution (\c IsotropicDistributionRecord is empty)
 * - \c celeritas::TransformRecord (ORANGE): a type-deleted transform, with an
 *   enumeration and an offset into a shared array of reals
 *
 * Records that reference variable-length data store an \c ItemRange or
 * \c ItemMap into a collection owned by the enclosing data struct:
 * - \c celeritas::MaterialRecord , \c celeritas::ElementRecord ,
 *   \c celeritas::IsotopeRecord : each has values calculated at setup, and
 *   materials and elements have an \c ItemRange of components
 * - \c celeritas::NonuniformGridRecord and \c celeritas::UniformGridRecord :
 *   ranges for the values and (optional) spline derivatives; the latter
 *   also nests a \c UniformGridData by value
 * - \c celeritas::VolumeRecord (geocel): a material plus ranges of parent
 *   and child volume instances
 * - \c celeritas::optical::SurfacePhysicsRecord : a range plus an \c ItemMap
 *   from local surface to physics surface
 * - ORANGE unit data: \c celeritas::LocalVolumeRecord ,
 *   \c celeritas::SurfacesRecord , \c celeritas::ConnectivityRecord ,
 *   \c celeritas::OrientedBoundingZoneRecord , and
 *   \c celeritas::detail::BvhTreeRecord
 *
 * Composite records nest other records by value or reference them by
 * \c ItemId :
 * - \c celeritas::XsGridRecord holds a lower and upper
 *   \c UniformGridRecord
 * - \c celeritas::ScintSpectrumRecord holds a range of
 *   \c ScintDistributionRecord , each of which points to an optional
 *   <code>ItemId<NonuniformGridRecord></code>
 * - \c celeritas::SimpleUnitRecord holds a \c SurfacesRecord and
 *   \c BvhTreeRecord by value and \c ItemMap s to other records;
 *   \c RectArrayRecord is its sibling for rectilinear arrays
 * - \c celeritas::TruncatedDistributionRecord is a template that nests an
 *   arbitrary distribution record
 *
 * Records that are composed of sub-records can be wrapped by a
 * \c ConstRefPolicy to navigate them with a single pointer.
 *
 * \section record_examples_orange Demonstration: ORANGE transforms
 *
 * \note To be refactored: this demonstration describes the transform data
 * layout that is being introduced in a follow-on change, and will be rewritten
 * as a general guide once more than one class uses these policies.
 *
 * ORANGE transforms store a closed set of polymorphic objects for device use.
 * Each transform with data has a plain record templated on precision, such as
 * \c TranslationRecord<T> or \c TransformationRecord<T> . One class template
 * per transform implements the algorithms once, taking the \c Ownership as a
 * parameter. This is the canonical example of the pattern: the
 * \c DistributionInserter / \c DistributionVisitor pair in
 * \c corecel/random will eventually be converted to conform to it.
 *
 * -# \em Setup: construction code builds a \c VariantTransform , a
 *    \c std::variant of the owning types. These values can be composed,
 *    inverted, simplified, hashed, compared, and exported through
 *    \c record() . These host-only operations are available only to owning
 *    instantiations.
 * -# \em Insertion: a \c TransformInserter is a visitor of the variant that
 *    copies \c t.record() into the collection of records for that type, then
 *    appends the type and the index within that collection.
 * -# \em Storage: \c TransformParamsData holds the types, the indices, and
 *    one \c Collection of records per transform type. It is copied to the
 *    device along with the rest of the ORANGE params.
 * -# \em Runtime: a \c TransformVisitor switches on the type, constructs the
 *    \c Ownership::const_reference object from a \em reference to the record
 *    in global memory, and calls the functor:
 *    \code
       TransformVisitor visit_transform{params.transforms};
       auto new_pos = visit_transform(
           [&pos](auto&& t) { return t.transform_down(pos); },
           daughter.trans_id);
 *    \endcode
 *    The record is never copied, the object is a single pointer, and the
 *    functor's algorithm loads exactly the members it uses through \c ldg .
 */

//---------------------------------------------------------------------------//
/*!
 * Hold a copy of a record.
 *
 * This is the \c Ownership::value policy for classes that can either own
 * their data (e.g., at setup time, in a \c std::variant ) or reference a
 * record in params data (at runtime). The policy is constructed from a record
 * and implements <code>get(&Record::member)</code> to access a record member
 * by reference.
 *
 * \par Example
 *
 * An algorithm class stores the policy and uses nothing else from it:
 * \code
   template<class T, Ownership W>
   class Translation
   {
     public:
       using RecordT = TranslationRecord<T>;
       explicit Translation(RecordPolicy_t<W, RecordT> policy);
       Array<T, 3> transform_up(Array<T, 3> const& pos) const
       {
           return pos + policy_.get(&RecordT::translation);
       }
     private:
       RecordPolicy_t<W, RecordT> policy_;
   };
 * \endcode
 * With \c Ownership::value (e.g., in a \c std::variant ) the policy owns a
 * copy of the record; with \c Ownership::const_reference (runtime) it is one
 * pointer into params data and \c translation() is a cached load.
 *
 * \internal See \rstref{the record policy documentation,api_records}.
 */
template<class R>
class OwningPolicy
{
  public:
    //! Copy the record
    explicit CELER_CONSTEXPR_FUNCTION OwningPolicy(R const& r) : rec_{r} {}

    //! Access a record member by reference
    template<class M>
    CELER_CONSTEXPR_FUNCTION M const& get(M R::* member) const
    {
        return rec_.*member;
    }

    //! Reference a sub-record without copying
    template<class M>
    CELER_CONSTEXPR_FUNCTION ConstRefPolicy<M> sub(M R::* member) const&
    {
        return ConstRefPolicy<M>{rec_.*member};
    }

    // Prevent returning reference to a temporary record
    template<class M>
    CELER_CONSTEXPR_FUNCTION ConstRefPolicy<M> sub(M R::*) const&& = delete;

    //! Access the whole record
    CELER_CONSTEXPR_FUNCTION R const& record() const { return rec_; }

  private:
    R rec_;
};

//---------------------------------------------------------------------------//
/*!
 * Reference a record in global memory.
 *
 * This is the \c Ownership::const_reference policy: the policy is a single
 * pointer, and each member access through \c get is a cached load via \c ldg .
 * The referenced record must outlive the policy. Use \c sub to reference a
 * composed record that is a member of this one without another pointer.
 *
 * \internal See \rstref{the record policy documentation,api_records}.
 */
template<class R>
class ConstRefPolicy
{
  public:
    //! Reference a record
    explicit CELER_CONSTEXPR_FUNCTION ConstRefPolicy(R const& r) : ptr_{&r} {}

    //! Prevent referencing a temporary record
    explicit CELER_CONSTEXPR_FUNCTION ConstRefPolicy(R const&&) = delete;

    //! Load a record member by value
    template<class M>
    CELER_CONSTEXPR_FUNCTION M get(M R::* member) const
    {
        return ldg(*ptr_, member);
    }

    //! Reference a sub-record (shares the pointer)
    template<class M>
    CELER_CONSTEXPR_FUNCTION ConstRefPolicy<M> sub(M R::* member) const
    {
        return ConstRefPolicy<M>{ptr_->*member};
    }

  private:
    R const* ptr_;
};

//---------------------------------------------------------------------------//
/*!
 * Select a record policy by ownership: value or const reference.
 *
 * \internal See \rstref{the record policy documentation,api_records}.
 */
template<Ownership W, class R>
struct RecordPolicy;

template<class R>
struct RecordPolicy<Ownership::value, R>
{
    using type = OwningPolicy<R>;
};

template<class R>
struct RecordPolicy<Ownership::const_reference, R>
{
    using type = ConstRefPolicy<R>;
};

template<Ownership W, class R>
using RecordPolicy_t = typename RecordPolicy<W, R>::type;

//---------------------------------------------------------------------------//
}  // namespace celeritas
