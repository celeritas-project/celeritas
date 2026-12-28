//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/transform/TransformData.hh
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Assert.hh"
#include "corecel/Macros.hh"
#include "corecel/Types.hh"
#include "corecel/cont/Array.hh"
#include "corecel/data/Collection.hh"
#include "geocel/Types.hh"
#include "orange/OrangeTypes.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * \page orange_transform_data Type-deleted records: ORANGE transforms
 *
 * ORANGE transforms illustrate how Celeritas stores a closed set of
 * polymorphic objects for device use. A single class template per transform
 * implements the math once. The \c Ownership template parameter decides
 whether an
 * instance owns its data (setup time) or references a record in global memory
 * (runtime). The pattern mirrors the \c DistributionInserter /
 * \c DistributionVisitor pair in \c corecel/random .
 *
 * \par Records and ownership
 *
 * Each transform with data has a plain record templated on precision, such as
 * \c TranslationRecord<T> (translation), \c RotationRecord<T> (rotation), and
 * \c TransformationRecord<T> (rotation, translation).
 The classes are templated on the precision \c T
 * and a \c Ownership enum, which selects the record policy from
 * \c corecel/data/RecordPolicy.hh :
 * - \c Ownership::value uses \c OwningPolicy , which stores the record by
 *   value. The object is self-contained, copyable, and comparable.
 * - \c Ownership::const_reference uses \c ConstRefPolicy , which stores a
 *   pointer to a record in params data. Every member access is a cached read
 *   through \c ldg (see \ref ldg ), so the twelve values of a transformation
 *   are loaded only when the math needs them.
 *
 * Both are constructed with <code>explicit Impl(RecordT const&)</code>.
 * The setup-time aliases \c TranslationVal , \c RotationVal , and
 * \c TransformationVal use
 * \c Ownership::value with \c real_type . The runtime types are
 * \c TranslationCref<T> , \c RotationCref<T> , and \c TransformationCref<T> ,
 also available as
 * \c TransformTypeTraits::runtime_type . Because the classes are generic,
 * float and double instantiations can coexist in one build.
 *
 * \par 1. Setup: std::variant
 *
 * Construction code (orangeinp, g4org, JSON input) builds a
 * \c VariantTransform , a \c std::variant of the owning types. These values
 * can be composed (\c apply_transform ), inverted (\c calc_inverse ),
 * simplified, hashed, compared, deduplicated
 * (\c orangeinp::detail::TransformDeduplicator ), and exported through
 * \c record() . These host-only operations are available only to owning
 * instantiations.
 *
 * \par 2. Insertion: TransformInserter
 *
 * \c TransformInserter wraps <code>HostVal<TransformParamsData>&</code> and
 * is a visitor of the variant:
 * <code>TransformId id = insert(variant)</code> calls \c std::visit
 * internally, or an overload can be called with a known type. Each overload
 * copies \c t.record() into the collection for that type, then appends the
 * type and the index within that collection. All \c NoTransformation inputs
 * share a single ID.
 *
 * \par 3. Storage: TransformParamsData
 *
 * \c TransformParamsData<W, M> holds \c types and \c indices (both indexed by
 * \c TransformId ) and one collection of records per transform type that has
 * data (\c translations , \c rotations , \c transformations ). \c
 NoTransformation has no
 * record. \c OrangeParamsData holds it as the \c transforms member, so it is
 * copied to the device along with the rest of the ORANGE params. There is no
 * corresponding state data.
 *
 * \par 4. Runtime: TransformVisitor
 *
 * \c TransformVisitor holds
 * <code>NativeCRef<TransformParamsData> const&</code>. Given a functor and a
 * \c TransformId , it switches on the type, constructs
 * <code>TransformTypeTraits<T>::runtime_type</code> from a \em reference to
 * the record in global memory, and calls the functor:
 * \code
   TransformVisitor visit_transform{params.transforms};
   auto new_pos = visit_transform(
       [&pos](auto&& t) { return t.transform_down(pos); },
       daughter.trans_id);
 * \endcode
 * The record is never copied. The reference-type object is a single pointer,
 * and the functor's math loads exactly the members it uses through \c ldg .
 *
 * \note Records must \em not define an \c ldg overload. A \c const_reference
 * device collection returns such types by value, which would leave the
 * reference-type transform pointing at a temporary.
 */

//---------------------------------------------------------------------------//
/*!
 * Data for a translation (no rotation).
 */
template<class T>
struct TranslationRecord
{
    Array<T, 3> translation{0, 0, 0};
};

//---------------------------------------------------------------------------//
/*!
 * Data for a rotation/reflection about the origin.
 *
 * The rotation matrix is indexed with C ordering, [i][j].
 */
template<class T>
struct RotationRecord
{
    SquareMatrix<T, 3> rotation{
        Array<T, 3>{1, 0, 0}, Array<T, 3>{0, 1, 0}, Array<T, 3>{0, 0, 1}};
};

/*!
 * Data for a rotation/reflection followed by a translation.
 *
 * The record is a composition of a \c RotationRecord and a
 * \c TranslationRecord (contiguous, 12 values), so a runtime transformation
 * needs only a single pointer to its data: the rotation and translation parts
 * reference sub-records through the same pointer.
 */
template<class T>
struct TransformationRecord
{
    RotationRecord<T> rotation;
    TranslationRecord<T> translation;
};

//---------------------------------------------------------------------------//
/*!
 * Persistent storage for type-deleted transforms.
 *
 * See \ref orange_transform_data . The \c types and \c indices are indexed by
 * \c TransformId ; the index is into the collection of records corresponding
 * to the type. An empty collection is valid (a universe with no daughters).
 */
template<Ownership W, MemSpace M>
struct TransformParamsData
{
    //// TYPES ////

    template<class T>
    using Items = Collection<T, W, M>;
    template<class T>
    using TransformItems = Collection<T, W, M, TransformId>;

    //// DATA ////

    TransformItems<TransformType> types;
    TransformItems<size_type> indices;

    Items<TranslationRecord<real_type>> translations;
    Items<RotationRecord<real_type>> rotations;
    Items<TransformationRecord<real_type>> transformations;

    //// METHODS ////

    //! True if consistently assigned
    explicit CELER_FUNCTION operator bool() const
    {
        return types.size() == indices.size();
    }

    //! Assign from another memory/ownership specialization
    template<Ownership W2, MemSpace M2>
    TransformParamsData& operator=(TransformParamsData<W2, M2> const& other)
    {
        CELER_EXPECT(other);

        types = other.types;
        indices = other.indices;
        translations = other.translations;
        rotations = other.rotations;
        transformations = other.transformations;

        CELER_ENSURE(static_cast<bool>(*this));
        return *this;
    }
};

//---------------------------------------------------------------------------//
}  // namespace celeritas
