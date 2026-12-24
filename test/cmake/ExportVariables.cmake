#------------------------------- -*- cmake -*- -------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#

cmake_minimum_required(VERSION 3.18...4.4)
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CeleritasOptionUtils.cmake")

# Normal variables supplied by a parent project bypass option cache creation.
set(CELERITAS_USE_VecGeom OFF)
celeritas_optional_package(VecGeom "Use VecGeom geometry")
set(CELERITAS_USE_Perfetto ON)
option(CELERITAS_USE_Perfetto "Perfetto tracing library" OFF)
if(DEFINED CACHE{CELERITAS_USE_VecGeom} OR DEFINED CACHE{CELERITAS_USE_Perfetto})
  message(FATAL_ERROR "Dependency switches should be normal variables")
endif()

# Cached switches, ordinary configuration, and forced packages still export.
set(CELERITAS_USE_PNG OFF CACHE BOOL "Enable PNG")
set(CELERITAS_DEBUG OFF CACHE BOOL "Enable assertions")
celeritas_force_package(nlohmann_json ON)

# Internal normal variables and unrelated cache entries should not export.
set(CELERITAS_INTERNAL_LOCAL ON)
set(UNRELATED_OPTION ON CACHE BOOL "Unrelated option")

celeritas_get_export_variables(_actual)
set(_expected
  CELERITAS_DEBUG
  CELERITAS_USE_Perfetto
  CELERITAS_USE_PNG
  CELERITAS_USE_VecGeom
  CELERITAS_USE_nlohmann_json
)
list(SORT _actual)
list(SORT _expected)
if(NOT _actual STREQUAL _expected)
  message(FATAL_ERROR "Expected '${_expected}', got '${_actual}'")
endif()
