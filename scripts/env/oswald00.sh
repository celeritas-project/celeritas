#!/bin/sh -ex
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#

if ! command -v load_system_env >/dev/null 2>&1; then
  printf "error: expected load_system_env helper function via build.sh or shell\n" >&2
  return 1
fi

export CXX=/usr/bin/g++-13
export CC=/usr/bin/gcc-13

CELER_SPACK_ENV=/auto/projects/celeritas/environments/celer-cuda
CELER_SPACK_VIEW=/auto/projects/celeritas/view/cuda
CELER_SPACK_OPT=/auto/projects/celeritas/opt/__spack_path_placeholder__/__spack_path_placeholder__/__spack_path_placeholder__/__spack_path_place

# Dispatch common loading to the 'excl' system
load_system_env excl || return $?

export CUDAARCHS=60
export CUDAFLAGS="-Werror all-warnings -Wno-deprecated-gpu-targets"
export CUDA_HOME=${CELER_SPACK_OPT}/cuda/12.9.1/rk3ijts
export CUDACXX=${CUDA_HOME}/bin/nvcc

if ! [ -d "${CUDA_HOME}" ]; then
  celerlog warning "CUDA_HOME=${CUDA_HOME} is not a directory"
fi
if ! [ -x "${CUDACXX}" ]; then
  celerlog error "CUDACXX=${CUDACXX} is not an executable"
  return 1
fi
