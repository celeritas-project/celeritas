//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file corecel/data/DeviceValue.hh
//---------------------------------------------------------------------------//
#pragma once

#include <cstddef>
#include <utility>

#include "corecel/Assert.hh"
#include "corecel/Types.hh"
#include "corecel/sys/Device.hh"
#include "corecel/sys/Stream.hh"
#include "corecel/sys/ThreadId.hh"

#include "DeviceAllocation.hh"
#include "ObserverPtr.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Host owner of a single value in device memory.
 *
 * This is used to pass a large object (such as a \c CoreParams reference) to
 * kernels by pointer rather than by value, and to give kernels and device
 * algorithms a single output value (such as the number of items selected by
 * \c select_if_async ). Like \c DeviceVector it is used only in host memory
 * and does not construct the value on device: it is either copied from host
 * or left uninitialized for a kernel to write.
 *
 * When constructed with a non-null \c StreamId, the allocation, copies, and
 * deallocation are ordered within that stream. The value may therefore be
 * destroyed immediately after enqueuing work that uses it.
 *
 * \code
    DeviceValue<CoreParamsRef> params{host_ref};
    launch(make_observer(params));

    DeviceValue<size_type> count{stream_id};
    select_if_async(..., make_observer(count), ..., stream_id);
    AsyncSnapshot<size_type> host_count;
    host_count.load_async(count);
   \endcode
 *
 * \sa AsyncSnapshot for loading the value to the host asynchronously.
 */
template<class T>
class DeviceValue
{
    static_assert(is_trivially_copyable_v<T>,
                  "DeviceValue type is not trivially copyable");

  public:
    //!@{
    //! \name Type aliases
    using value_type = T;
    //!@}

  public:
    //! Construct without allocating
    DeviceValue() = default;

    // Allocate an uninitialized value
    explicit DeviceValue(StreamId stream);

    // Allocate and copy a value from host
    explicit DeviceValue(T const& value, StreamId stream = {});

    // Swap with another value
    inline void swap(DeviceValue& other) noexcept;

    // Copy a value from host
    inline void assign(T const& value);

    // Copy the value to the host, waiting for its stream
    inline T copy_to_host() const;

    //// ACCESSORS ////

    //! Whether storage is allocated
    explicit operator bool() const { return !allocation_.empty(); }

    //! Stream used for allocation and copies (null if synchronous)
    StreamId stream_id() const { return allocation_.stream_id(); }

    // Raw pointer to device data (dangerous!)
    inline T* data();

    // Raw pointer to device data (dangerous!)
    inline T const* data() const;

  private:
    DeviceAllocation allocation_;
};

// Swap two values
template<class T>
inline void swap(DeviceValue<T>& a, DeviceValue<T>& b) noexcept;

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Allocate an uninitialized value.
 *
 * If the stream is null, the allocation is synchronous.
 */
template<class T>
DeviceValue<T>::DeviceValue(StreamId stream)
    : allocation_{stream ? DeviceAllocation{sizeof(T), stream}
                         : DeviceAllocation{sizeof(T)}}
{
}

//---------------------------------------------------------------------------//
/*!
 * Allocate and copy a value from host.
 *
 * If the stream is null, the allocation and copy are synchronous.
 */
template<class T>
DeviceValue<T>::DeviceValue(T const& value, StreamId stream)
    : DeviceValue{stream}
{
    this->assign(value);
}

//---------------------------------------------------------------------------//
/*!
 * Swap with another value.
 */
template<class T>
void DeviceValue<T>::swap(DeviceValue& other) noexcept
{
    using std::swap;
    swap(allocation_, other.allocation_);
}

//---------------------------------------------------------------------------//
/*!
 * Copy a value from host.
 */
template<class T>
void DeviceValue<T>::assign(T const& value)
{
    CELER_EXPECT(*this);
    allocation_.copy_to_device(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        {reinterpret_cast<std::byte const*>(&value), sizeof(T)});
}

//---------------------------------------------------------------------------//
/*!
 * Copy the value to the host, waiting for its stream.
 *
 * Use \c AsyncSnapshot to load the value without blocking.
 */
template<class T>
T DeviceValue<T>::copy_to_host() const
{
    CELER_EXPECT(*this);
    T result;
    allocation_.copy_to_host(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        {reinterpret_cast<std::byte*>(&result), sizeof(T)});
    if (auto stream = this->stream_id())
    {
        celeritas::device().stream(stream).sync();
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
 * Get a device data pointer.
 */
template<class T>
T* DeviceValue<T>::data()
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    return reinterpret_cast<T*>(allocation_.device_ref().data());
}

//---------------------------------------------------------------------------//
/*!
 * Get a device data pointer.
 */
template<class T>
T const* DeviceValue<T>::data() const
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    return reinterpret_cast<T const*>(allocation_.device_ref().data());
}

//---------------------------------------------------------------------------//
/*!
 * Swap two values.
 */
template<class T>
void swap(DeviceValue<T>& a, DeviceValue<T>& b) noexcept
{
    return a.swap(b);
}

//---------------------------------------------------------------------------//
//! Create an observer pointer from a device value.
template<class T>
ObserverPtr<T, MemSpace::device> make_observer(DeviceValue<T>& dv) noexcept
{
    return ObserverPtr<T, MemSpace::device>{dv.data()};
}

//---------------------------------------------------------------------------//
//! Create an observer pointer from a const device value.
template<class T>
ObserverPtr<T const, MemSpace::device> make_observer(
    DeviceValue<T> const& dv) noexcept
{
    return ObserverPtr<T const, MemSpace::device>{dv.data()};
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
