#------------------------------- -*- cmake -*- -------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Minimal Geant4 application with Celeritas offloading capabilities
#-----------------------------------------------------------------------------#

cmake_minimum_required(VERSION 3.18...4.1)
project(offload-template VERSION 0.1.0 LANGUAGES CXX)

# Only necessary for the CI
# Users can export Celeritas_ROOT or set CMAKE_INSTALL_PREFIX
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/..")

#-----------------------------------------------------------------------------#
# Find packages
find_package(Celeritas 0.8 REQUIRED)
find_package(Geant4)

if(NOT Celeritas_FOUND)
  message(FATAL_ERROR
    "No Celeritas installation found.\n"
    "Export Celeritas_ROOT=/path/to/celeritas/install or use CMAKE_INSTALL_PREFIX"
  )
endif()

if(NOT CELERITAS_USE_Geant4)
  message(SEND_ERROR "This example requires Geant4 support "
    "to be enabled in Celeritas")
endif()

#-----------------------------------------------------------------------------#
# Configure build info strings for use by run-offload.cc
configure_file("BuildInfo.hh.in" "BuildInfo.hh")

#-----------------------------------------------------------------------------#
# Add executable

macro(polysource_append var filename_we)
  list(APPEND ${var} "${filename_we}.cc")
  if(CELERITAS_USE_CUDA OR CELERITAS_USE_HIP)
    list(APPEND ${var} "${filename_we}.cu")
  endif()
endmacro()


set(SOURCES
  src/ActionInitialization.cc
  src/DetectorConstruction.cc
  src/EventAction.cc
  src/MakeCelerOptions.cc
  src/PrimaryGeneratorAction.cc
  src/SensitiveDetector.cc
)
polysource_append(SOURCES src/StepDiagnostic)

add_executable(run-offload
  run-offload.cc
  ${SOURCES}
)

target_include_directories(run-offload PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
)

# Use special linking macros to support CUDA+VecGeom when used
celeritas_target_link_libraries(run-offload PRIVATE
  ${Geant4_LIBRARIES}
  Celeritas::celeritas # for user action
  Celeritas::G4
  Celeritas::ExtStdFilesystem # for std::filesystem in run-offload.cc
)
