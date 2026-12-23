#------------------------------- -*- cmake -*- -------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#

if(CELERITAS_ENABLE_TESTING)
  celeritas_get_pyenv(CELER_PYTHONENV)
  set(CELER_PYTHON "$<TARGET_FILE:Python::Interpreter>")

  if(CELERITAS_USE_OpenMP)
    # Since Celeritas doesn't specify num_threads in its openmp launch parameters,
    # kernels *should* use 4 threads by default
    set(CELER_OMP_ENV "OMP_NUM_THREADS=4" "OMP_THREAD_LIMIT=8")
    set(CELER_PROCESSORS PROCESSORS 4)
  else()
    set(CELER_OMP_ENV)
    set(CELER_PROCESSORS)
  endif()
  set(CELER_APP_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/data")

  # Set environment variables from Geant4-exported configuration or
  # environment currently used only for CTest setup
  celeritas_get_g4env(CELER_G4ENV)
  # Set option to disable GPU environment
  celeritas_get_disable_device(CELER_DISABLE_DEVICE)
endif()

#-----------------------------------------------------------------------------#
# Application utils
#-----------------------------------------------------------------------------#

celeritas_add_library(celer_app_utils STATIC
  CliUtils.cc
)
set_target_properties(celer_app_utils PROPERTIES
  FOLDER "lib"
)
celeritas_target_link_libraries(celer_app_utils
  PUBLIC CLI11::CLI11
  PRIVATE Celeritas::corecel Celeritas::ExtMPI
)

celeritas_target_include_directories(celer_app_utils
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

#-----------------------------------------------------------------------------#
# Helper apps
#-----------------------------------------------------------------------------#

# Configuration output
celeritas_add_executable(celer-config celer-config.cc)
celeritas_target_link_libraries(celer-config PRIVATE
  Celeritas::corecel
  nlohmann_json::nlohmann_json
  CLI11::CLI11
  celer_app_utils
)

# Target to run celer-config
add_custom_target(print-config
  COMMAND "$<TARGET_FILE:celer-config>" "-d" "--indent" -1
  VERBATIM
  DEPENDS celer-config
)

# Orange JSON updater script
celeritas_add_executable(orange-update orange-update.cc)
celeritas_target_link_libraries(orange-update PRIVATE
  Celeritas::orange
  nlohmann_json::nlohmann_json
  CLI11::CLI11
  celer_app_utils
)

# Exporter
celeritas_add_executable(celer-export-geant celer-export-geant.cc)
celeritas_target_link_libraries(celer-export-geant PRIVATE
  Celeritas::celeritas
  CLI11::CLI11
  celer_app_utils
)

add_subdirectory(celer-sim)
add_subdirectory(celer-g4)
add_subdirectory(celer-geo)
add_subdirectory(celer-optical)

#-----------------------------------------------------------------------------#
# TESTS
#-----------------------------------------------------------------------------#

if(NOT CELERITAS_ENABLE_TESTING)
  return()
endif()
set(_geant_test_inp "${CELER_APP_DATA_DIR}/four-steel-slabs.gdml")
if(CELERITAS_USE_ROOT AND CELERITAS_USE_Geant4)
  set(_needs_g4_root)
else()
  set(_needs_g4_root DISABLED true)
endif()

add_test(NAME "app/celer-export-geant"
  COMMAND "$<TARGET_FILE:celer-export-geant>"
  "${_geant_test_inp}" "" "test-data.root"
)
set_tests_properties("app/celer-export-geant" PROPERTIES
  ENVIRONMENT "${CELER_G4ENV}"
  REQUIRED_FILES "${_geant_test_inp}"
  LABELS "app"
  ${_needs_g4_root}
)

#-----------------------------------------------------------------------------#
