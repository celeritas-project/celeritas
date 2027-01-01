#!/bin/sh -ex
# Settings for apptainer-based Claude on ExCL: the dunesw spack view (CUDA or
# HIP) is selected by the env script that the user sourced beforehand.

# Disable device code at runtime only if no usable GPU is visible (e.g.
# apptainer launched without --nv/--rocm, or a host without a GPU). rocm-smi is
# not functional inside the container (missing python bindings), so probe AMD
# GPUs with rocminfo, using the view's Heterogeneous System Architecture runtime
# if present.
_celer_amd_gpu() {
  [ -e /dev/kfd ] || return 1
  LD_LIBRARY_PATH="${SPACK_ENV_VIEW:+${SPACK_ENV_VIEW}/lib:}${LD_LIBRARY_PATH}" \
    rocminfo 2>/dev/null | grep -q 'Name: *gfx'
}
if nvidia-smi -L >/dev/null 2>&1; then
  :
elif _celer_amd_gpu; then
  :
else
  echo "note: no GPU detected; setting CELER_DISABLE_DEVICE=1" >&2
  export CELER_DISABLE_DEVICE=1
fi
unset -f _celer_amd_gpu
export CXX=/usr/bin/g++-13
export CC=/usr/bin/gcc-13
export CUDAARCHS="60;70;80;90;120"

export USER="${USER:-$(id -un)}"
export LC_ALL=C
# Locations come from the apptainer launcher (claude-excl-celer.sh): TMPDIR,
# XDG_CACHE_HOME, and CCACHE_DIR are bound to scratch/persistent storage, as
# are /work/build and /work/install (see the presets: build in ../build,
# install in ../install relative to the source).
if [ -z "${CCACHE_DIR}" ] || [ -z "${TMPDIR}" ]; then
  echo "error: CCACHE_DIR and TMPDIR must be set (run via claude-excl-celer.sh)" >&2
  return 1
fi
export CCACHE_TEMPDIR="${TMPDIR}/ccache"
mkdir -p "${CCACHE_TEMPDIR}"
# Share cache hits regardless of source/build location
export CCACHE_BASEDIR="$(git rev-parse --show-toplevel 2>/dev/null || $HOME)"
export CCACHE_NOHASHDIR=1

# Build/install roots and worktree name used by scripts/cmake-presets/
# claude-excl.json: builds go to
#   $CELER_BUILD_ROOT/celeritas/<worktree>-<preset>
# (the main checkout at /work/src is named "main"). Presets cannot set
# defaults for environment variables, so they are defined here.
: "${CELER_BUILD_ROOT:=/work/build}"
: "${CELER_INSTALL_ROOT:=/work/install}"
if [ -z "${CELER_WT_NAME}" ]; then
  CELER_WT_NAME=$(basename "$(git rev-parse --show-toplevel 2>/dev/null || pwd)")
  [ "${CELER_WT_NAME}" = src ] && CELER_WT_NAME=main
fi
export CELER_BUILD_ROOT CELER_INSTALL_ROOT CELER_WT_NAME

# Require that the user has already sourced one of the view environment
# scripts (/auto/projects/celeritas/environments/scripts/dunesw-{cuda,hip}-env.sh).
# They set SPACK_ENV_VIEW and put the view on PATH, CMAKE_PREFIX_PATH,
# PKG_CONFIG_PATH, etc., along with FHICL_FILE_PATH and FW_SEARCH_PATH.
if [ -z "${SPACK_ENV_VIEW}" ]; then
  echo "error: source /auto/projects/celeritas/environments/scripts/dunesw-{cuda,hip}-env.sh first" >&2
  return 1
fi
if [ -x "${SPACK_ENV_VIEW}/bin/nvcc" ]; then
  export CUDACXX=${SPACK_ENV_VIEW}/bin/nvcc
fi

# HIP views (e.g. celer-hip) have no env script: point clang/hipcc at the view,
# without overriding anything already set (e.g. by the dunesw env script)
if [ -x "${SPACK_ENV_VIEW}/bin/hipcc" ]; then
  : "${ROCM_PATH:=${SPACK_ENV_VIEW}}"; export ROCM_PATH
  : "${LLVM_PATH:=${SPACK_ENV_VIEW}}"; export LLVM_PATH
  : "${HIP_CLANG_PATH:=${SPACK_ENV_VIEW}/bin}"; export HIP_CLANG_PATH
  : "${HIP_COMPILER:=clang}"; export HIP_COMPILER
  : "${HIP_PLATFORM:=amd}"; export HIP_PLATFORM
  : "${HIP_DEVICE_LIB_PATH:=${SPACK_ENV_VIEW}/amdgcn/bitcode}"; export HIP_DEVICE_LIB_PATH
  : "${HIPCC_COMPILE_FLAGS_APPEND:=--rocm-path=${SPACK_ENV_VIEW} -isystem ${SPACK_ENV_VIEW}/include}"; export HIPCC_COMPILE_FLAGS_APPEND
  : "${HIPCC_LINK_FLAGS_APPEND:=--rocm-path=${SPACK_ENV_VIEW}}"; export HIPCC_LINK_FLAGS_APPEND
  : "${HIPFLAGS:=--rocm-path=${SPACK_ENV_VIEW}}"; export HIPFLAGS
fi
