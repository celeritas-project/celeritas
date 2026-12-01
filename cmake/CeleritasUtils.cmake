#------------------------------- -*- cmake -*- -------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#[=======================================================================[.rst:

CeleritasUtils
--------------

Miscellaneous utility functions.

.. command:: celeritas_filter_minimum_cuda_arch

  Check CUDA compute architecture compatibility::

    celeritas_filter_minimum_cuda_arch(<var> <minimum>)

  The code will copy versions from CMAKE_CUDA_ARCHITECTURES that meet the minimum
  compute variable to the output variable. The result may be empty if no provided
  versions are supported.

.. command:: celeritas_version_to_hex

  Convert a version number to a C-formatted hexadecimal string::

    celeritas_version_to_hex(<var> <version_prefix>)

  The code will set a version to zero if ``<version_prefix>_VERSION`` is not
  found. If ``<version_prefix>_MAJOR`` is defined it will use that; otherwise
  it will try to split the version into major/minor/patch.

.. command:: celeritas_get_g4libs

  Construct a list of Geant4 libraries for linking by adding a ``Geant4::G4``
  prefix and the necessary suffix::

    celeritas_get_g4libs(<var> [<lib> ...])

  Example::

    celeritas_get_g4libs(_g4libs geometry persistency)
    target_link_library(foo ${_g4libs})

  If Geant4 is unavailable, the result will be empty.

.. command:: celeritas_get_g4env

  Set a persistent cache variable from the Geant4 library CMake's
  configured data location, overriding from environment variables if present.
  This variable is persistent across configurations and is fetched into the
  provided variable <var>::

    celeritas_get_g4env(<var>)

.. command:: celeritas_get_disable_device

  Set a variable based on the CELER_DISABLE_DEVICE environment, which
  can be used to disable GPU tests::

    celeritas_get_disable_device(<var>)

.. command:: celeritas_get_pyenv

  Use cache variables (set in the main Celeritas CMake) to construct environment
  variables for a Python command, currently to manage the package path and
  warnings.

    celeritas_get_pyenv(<var>)

#]=======================================================================]
include_guard(GLOBAL)

#-----------------------------------------------------------------------------#
function(celeritas_filter_minimum_cuda_arch var min_version)
  set(_result)
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    # Preserve CMake meta-values
    if(_arch STREQUAL "all" OR _arch STREQUAL "all-major" OR _arch STREQUAL "native")
      list(APPEND _result "${_arch}")
      continue()
    endif()

    # Strip optional CMake architecture suffix (e.g. "80-real", "90-virtual")
    string(REGEX REPLACE "-.*$" "" _arch_num "${_arch}")
    if(_arch_num MATCHES "^[0-9]+$")
      if(_arch_num GREATER_EQUAL min_version)
        list(APPEND _result "${_arch}")
      endif()
    else()
      message(AUTHOR_WARNING "Unknown CUDA architecture entry '${_arch}'")
    endif()
  endforeach()

  set(${var} "${_result}" PARENT_SCOPE)
endfunction()

#-----------------------------------------------------------------------------#
function(celeritas_version_to_hex var version)
  if(DEFINED "${version}_MAJOR")
    set(_MAJOR "${${version}_MAJOR}")
    set(_MINOR "${${version}_MINOR}")
    set(_PATCH "${${version}_PATCH}")
  elseif(DEFINED "${version}")
    # Split version into components
    string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)" _match "${${version}}")
    if(NOT _match)
      message(AUTHOR_WARNING
        "Failed to parse version string for ${version}=\"${${version}}\":
        _match=${_match}"
      )
    endif()
    set(_MAJOR "${CMAKE_MATCH_1}")
    set(_MINOR "${CMAKE_MATCH_2}")
    set(_PATCH "${CMAKE_MATCH_3}")
  endif()
  # Set any empty or undefined values to zero
  foreach(var IN ITEMS _MAJOR _MINOR _PATCH)
    if(NOT "${${var}}")
      set(${var} 0)
    elseif("${${var}}" GREATER 255)
      # Prevent overflow: e.g. hip 7.14.60850
      set(${var} 255)
    endif()
  endforeach()
  # Add an extra 1 up front and strip it to zero-pad
  math(EXPR _temp_version
    "((256 + ${_MAJOR}) * 256 + ${_MINOR}) * 256 + ${_PATCH}"
    OUTPUT_FORMAT HEXADECIMAL
  )
  string(SUBSTRING "${_temp_version}" 3 -1 _temp_version)
  set(${var} "0x${_temp_version}" PARENT_SCOPE)
endfunction()

#-----------------------------------------------------------------------------#

function(celeritas_get_g4libs var)
  set(_result)
  if(NOT CELERITAS_USE_Geant4)
    # No Geant4, no libs
  elseif(Geant4_VERSION VERSION_LESS 10.6)
    # Old Geant4 doesn't have granularity
    set(_result ${Geant4_LIBRARIES})
  else()
    # Determine the default library extension
    if(TARGET Geant4::G4global-static)
      set(_g4_static TRUE)
    else()
      set(_g4_static FALSE)
    endif()
    if(TARGET Geant4::G4global)
      set(_g4_shared TRUE)
    else()
      set(_g4_shared FALSE)
    endif()
    if(NOT _g4_static OR (BUILD_SHARED_LIBS AND _g4_shared))
      # Use shared if static is unavailable, or if shared is available and we're
      # building shared
      set(_ext "")
    else()
      set(_ext "-static")
    endif()

    foreach(_shortlib IN LISTS ARGN)
      set(_lib Geant4::G4${_shortlib}${_ext})
      if(TARGET "${_lib}")
        list(APPEND _result "${_lib}")
      elseif(_shortlib STREQUAL "persistency")
        # Workaround for differing target names in 11.2.0,1 for G4persistency
        # We do this here and not in FindGeant4 because we have no
        # guarantee projects using Celeritas and Geant4 won't mess with target
        # names themselves (and if we had to create a "celeritas::" target,
        # we'd still have to specialize here).
        list(APPEND _result Geant4::G4mctruth${_ext} Geant4::G4geomtext${_ext})
        if(TARGET "Geant4::G4gdml${_ext}")
          list(APPEND _result Geant4::G4gdml${_ext})
        endif()
      elseif(_shortlib STREQUAL "tasking")
        # Same workaround for tasking, which was split between G4global and G4run
        # from 11.1
        list(APPEND _result Geant4::G4run${_ext} Geant4::G4global${_ext})
      else()
        message(AUTHOR_WARNING "No Geant4 library '${_lib}' exists")
      endif()
    endforeach()
    # This avoids "ld: warning: ignoring duplicate libraries:"
    list(REMOVE_DUPLICATES _result)
  endif()
  set(${var} "${_result}" PARENT_SCOPE)
endfunction()

#-----------------------------------------------------------------------------#

function(celeritas_get_g4env var)
  if(NOT DEFINED CELERITAS_G4ENV)
    set(_result)
    foreach(_ds IN LISTS Geant4_DATASETS)
      set(_key ${Geant4_DATASET_${_ds}_ENVVAR})
      set(_val ${Geant4_DATASET_${_ds}_PATH})
      set(_env "$ENV{${_key}}")
      if(_env AND NOT _env STREQUAL _val)
        message(VERBOSE "CELERITAS_G4ENV: using ${_key}=${_env} from user environment")
        list(APPEND _result "${_key}=${_env}")
      else()
        list(APPEND _result "${_key}=${_val}")
      endif()
    endforeach()
    set(CELERITAS_G4ENV "${_result}" CACHE INTERNAL "Environment variables used for CTest")
  endif()
  set(${var} "${CELERITAS_G4ENV}" PARENT_SCOPE)
endfunction()

#-----------------------------------------------------------------------------#

function(celeritas_get_disable_device var)
  if(NOT DEFINED CELERITAS_DISABLE_DEVICE)
    if(CELERITAS_USE_CUDA OR CELERITAS_USE_HIP)
      if("$ENV{CELER_DISABLE_DEVICE}")
        message(WARNING
          "Disabling GPU testing because CELER_DISABLE_DEVICE is set"
        )
        set(_DISABLE TRUE)
      else()
        set(_DISABLE FALSE)
      endif()
    else()
      # No device support
      set(_DISABLE TRUE)
    endif()
    set(CELERITAS_DISABLE_DEVICE "${_DISABLE}" CACHE INTERNAL "Whether to disable GPU when testing")
  else()
    # Warn (once per configure) if the environment changed since caching
    get_property(_checked GLOBAL PROPERTY CELERITAS_DISABLE_DEVICE_CHECKED)
    if(NOT _checked AND (CELERITAS_USE_CUDA OR CELERITAS_USE_HIP))
      set_property(GLOBAL PROPERTY CELERITAS_DISABLE_DEVICE_CHECKED TRUE)
      set(_env_disable FALSE)
      if("$ENV{CELER_DISABLE_DEVICE}")
        set(_env_disable TRUE)
      endif()
      if(CELERITAS_DISABLE_DEVICE AND NOT _env_disable)
        message(WARNING
          "GPU testing is disabled because CELER_DISABLE_DEVICE was set when "
          "first configured, but it is no longer set: reconfigure with "
          "'-U CELERITAS_DISABLE_DEVICE' to enable GPU testing"
        )
      elseif(NOT CELERITAS_DISABLE_DEVICE AND _env_disable)
        message(WARNING
          "GPU testing is enabled, but CELER_DISABLE_DEVICE is now set in "
          "the environment: unset it before testing, or reconfigure with "
          "'-U CELERITAS_DISABLE_DEVICE' to disable GPU testing"
        )
      endif()
    endif()
  endif()
  set(${var} "${CELERITAS_DISABLE_DEVICE}" PARENT_SCOPE)
endfunction()

#-----------------------------------------------------------------------------#

function(celeritas_get_pyenv var)
  set(_result)
  if(CELERITAS_USE_Python)
    set(_result
      "CMAKE_CURRENT_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "CMAKE_CURRENT_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    )
    foreach(_var PATH WARNINGS)
      # Note: use string comparison because 'ignore' evaluates as false
      if(NOT CELERITAS_PYTHON${_var} STREQUAL "")
        list(APPEND _result
          "PYTHON${_var}=${CELERITAS_PYTHON${_var}}"
        )
      endif()
    endforeach()
  endif()
  set(${var} "${_result}" PARENT_SCOPE)
endfunction()


#-----------------------------------------------------------------------------#
