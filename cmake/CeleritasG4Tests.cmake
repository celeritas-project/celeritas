#------------------------------- -*- cmake -*- -------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#[=======================================================================[.rst:

CeleritasG4Tests
----------------

Add all available permutations of tests for executables managed by the Geant4
run manager.

.. warning:: This cmake file *must* be included in the same scope as it is used
   due to internal directory-scoped variables. This requirement may be relaxed
   in the future.

.. command:: celeritas_add_g4_tests

  This will add all permutations of available G4 run managers (serial, MT,
  tasking) and Celeritas runtimes (cpu, gpu, disable)::

  celeritas_g4_add_tests(
    <target>
    [NAME string]        # test name (default: target)
    [WRAP executable]    # call this executable by prepending to COMMAND list
    [ARGS arg [...]]     # passed to command line
    [LABELS label [...]] # tagged in CTestFile
    [RMTYPE [serial] [mt] [task]] # run manager
    [DISABLE_RMTYPE [serial] [mt] [task]] # disabled run manager
    [OFFLOAD [cpu] [gpu] [g4] [ko]] # offload/disable/kill
    [DISABLE]            # display but don't run
    [WILL_FAIL]          # expect the test to exit with a failure
  )


  Note that DISABLE silently overrides WILL_FAIL.

Variables
^^^^^^^^^

``CELERITASTEST_G4NT`` : str
  Force the G4 run manager to use this number of threads for workers/thread pool (MT and Task modes).

#]=======================================================================]

include_guard()

include(CeleritasUtils)

if(NOT DEFINED Geant4_VERSION OR NOT DEFINED Celeritas_VERSION)
  message(FATAL_ERROR
    "This file must be included after Celeritas and Geant4 have been found"
  )
endif()

celeritas_get_g4env(_celer_g4_test_env)

if(CELERITAS_USE_MPI)
  list(APPEND _celer_g4_test_env "CELER_DISABLE_PARALLEL=1")
endif()

# Get correct capitalization for run manager type
set(_rm_serial Serial)
set(_rm_mt MT)
set(_rm_task Tasking)

# Set whether run manager is available
set(_rm_avail_serial TRUE)
set(_rm_avail_mt TRUE)
set(_rm_avail_task TRUE)
if(NOT Geant4_multithreaded_FOUND)
  set(_rm_avail_mt FALSE)
endif()
if(Geant4_VERSION VERSION_LESS 11.0)
  set(_rm_avail_task FALSE)
endif()

# Set default number of threads allowed for mt/task jobs
set(CELERITASTEST_G4NT "2" CACHE STRING
  "Default number of threads to use in CeleritasG4Tests")
mark_as_advanced(CELERITASTEST_G4NT)

# Set up a single G4 ctest with correct environment variables and labels.
# 'dwf' = "DISABLED", "WILL_FAIL", or empty
# Extra arguments are passed to set_tests_properties.
function(celeritas_g4_set_tests_properties test_names label_list offload rmtype dwf)
  if(NOT DEFINED _rm_${rmtype})
    message(SEND_ERROR "Invalid run manager type '${rmtype}'")
  endif()
  set(_env
    ${_celer_g4_test_env}
    "CELER_OFFLOAD=${offload}" # Used only by test framework for now
    "G4RUN_MANAGER_TYPE=${_rm_${rmtype}}"
  )
  if(offload STREQUAL "cpu")
    if(CELERITAS_USE_CUDA OR CELERITAS_USE_HIP)
     list(APPEND _env "CELER_DISABLE_DEVICE=1")
    endif()
  elseif(offload STREQUAL "gpu")
    list(APPEND _extra_props RESOURCE_LOCK gpu)
    list(APPEND label_list gpu)
    celeritas_get_disable_device(_disable_device)
    if(_disable_device)
      set(dwf DISABLED)
    endif()
  elseif(offload STREQUAL "g4")
    list(APPEND _env "CELER_DISABLE=1")
  elseif(offload STREQUAL "ko")
    list(APPEND _env "CELER_KILL_OFFLOAD=1")
  else()
    message(SEND_ERROR "Invalid offload type ${offload}")
  endif()
  if(NOT rmtype STREQUAL "serial")
    list(APPEND _env "G4FORCENUMBEROFTHREADS=${CELERITASTEST_G4NT}")
    list(APPEND _extra_props PROCESSORS ${CELERITASTEST_G4NT})
  endif()
  if(dwf)
    list(APPEND _extra_props "${dwf}" TRUE)
  endif()

  set_tests_properties(${test_names} PROPERTIES
    ENVIRONMENT "${_env}"
    LABELS "${label_list}"
    ${_extra_props}
    ${ARGN}
  )
endfunction()

function(celeritas_g4_add_tests target)
  cmake_parse_arguments(PARSE "DISABLE;WILL_FAIL" "NAME"
    "WRAP;ARGS;LABELS;RMTYPE;DISABLE_RMTYPE;OFFLOAD" ${ARGN})
  if(PARSE_UNPARSED_ARGUMENTS)
    message(SEND_ERROR "Unknown keywords given to celeritas_g4_add_tests(): "
            "\"${PARSE_UNPARSED_ARGUMENTS}\"")
  endif()

  if(NOT PARSE_NAME)
    set(PARSE_NAME ${target})
  endif()
  if(NOT PARSE_RMTYPE)
    set(PARSE_RMTYPE serial mt task)
  endif()
  if(NOT PARSE_OFFLOAD)
    set(PARSE_OFFLOAD gpu cpu g4 ko)
  endif()
  foreach(_offload IN LISTS PARSE_OFFLOAD)
    foreach(_rmtype IN LISTS PARSE_RMTYPE)
      set(_disable ${PARSE_DISABLE})
      if(_rmtype IN_LIST PARSE_DISABLE_RMTYPE)
        set(_disable TRUE)
      endif()
      if(NOT _rm_avail_${_rmtype})
        set(_disable TRUE)
      endif()
      if(_disable)
        set(_dwf DISABLED)
      elseif(PARSE_WILL_FAIL)
        set(_dwf WILL_FAIL)
      else()
        set(_dwf)
      endif()

      set(_test_name "${PARSE_NAME}:${_offload}:${_rmtype}")
      add_test(NAME "${_test_name}" COMMAND ${PARSE_WRAP} "$<TARGET_FILE:${target}>" ${PARSE_ARGS})
      celeritas_g4_set_tests_properties(
        "${_test_name}"
        "${PARSE_LABELS}" "${_offload}" "${_rmtype}"
        "${_dwf}" # DISABLED or WILL_FAIL
      )
      if(PARSE_WRAP)
        set_property(TEST "${_test_name}"
          APPEND PROPERTY ENVIRONMENT
            "CELER_TEST_NAME=${_test_name}"
        )
      endif()
    endforeach()
  endforeach()
endfunction()

#-----------------------------------------------------------------------------#
