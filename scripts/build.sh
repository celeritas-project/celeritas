#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#

set -e

_usage() {
  echo "Usage: $0 [--no-build] PRESET_NAME [CMAKE_ARGS...]"
  echo "       $0 [-h | --help]"
  echo "       $0 [-L | --list-presets]"
}

_help() {
  echo '
Intelligently set up and run CMake using presets and user-defined environment
scripts that live in "scripts/cmake-presets". This is intended primarily for
developers.
1. Determine the system name
2. Source environment file for the system at 'scripts/env' (if available)
3. Include or symbolically link the CMake user settings from
   'scripts/cmake-presets'
4. Search for ccache and set CCACHE_PROGRAM if found
5. Forward additional arguments to CMake for configuring
6. Configure
7. Build, if the presets file is configured to do so
8. Run tests, if the presets file is configured to do so

Informational messages are printed to stderr.
Important variables (CMAKE, ENV_SCRIPT) and CMake preset lists
are sent to stdout.
'
}

# Print a colorful message to stderr
celerlog() {
  level=$1
  message=$2

  case "${level}" in
    debug)
      color="2;37;40"
      printf "\033[%sm%s\033[0m\n" "${color}" "${message}" >&2
      return
      ;;
    info) color="32;40"; level="INFO" ;;
    warning) color="33;40"; level="WARNING" ;;
    error) color="31;40"; level="ERROR" ;;
    *) color="37;40" ;;
  esac

  printf "\033[%sm%s:\033[0m %s\n" "${color}" "${level}" "${message}" >&2
}

log() {
  celerlog "$@"
}

# Get the hostname, trying to account for being on a compute node or cluster or image
fancy_hostname() {
  sys="${CELER_HOSTNAME}"
  how=CELER_HOSTNAME
  if [ -z "${sys}" ]; then
    sys="${LMOD_SYSTEM_NAME}"
    how=LMOD_SYSTEM_NAME
  fi
  if [ -z "${sys}" ] && [ "${CLAUDE_CODE_REMOTE}" = "true" ]; then
    # Claude Code cloud session: see scripts/dev/claude-cloud-setup.sh
    sys=claude-cloud
    how=CLAUDE_CODE_REMOTE
  fi
  if [ -z "${sys}" ]; then
    sys="$(uname -n)"
    how=uname
    # Trim login/compute from head of string
    case "${sys}" in
      login[0-9]*.*|compute[0-9]*.*) sys=${sys#*.} ;;
    esac
    # Trim all but the first component
    sys=${sys%%.*}
  fi
  if [ -n "${sys}" ]; then
    log debug "Determined system name via ${how}: ${sys} (override with CELER_HOSTNAME)"
    printf '%s\n' "${sys}"
  fi
}

# Determine the environment script for the given hostname
get_system_env() {
  ENV_SCRIPT="${CELER_SOURCE_DIR}/scripts/env/$1.sh"
  if [ ! -f "${ENV_SCRIPT}" ]; then
    log debug "No environment script exists at ${ENV_SCRIPT}"
  else
    log info "Found environment script at ${ENV_SCRIPT}"
    printf '%s\n' "${ENV_SCRIPT}"
  fi
}

# Source a script safely (make sure this is not executed as a subshell)
source_script() {
  set +e
  if ! . "$1"; then
    log error "Failed to source '$1'"
    exit 1
  fi
  set -e
}

# Allow downstream scripts (e.g., excl) to load additional source files
load_system_env() {
  env_script_="$(get_system_env "${1}")"
  if [ -z "${env_script_}" ]; then
    log error "Failed to find environment script for '$1'"
    return 1
  else
    source_script "${env_script_}"
  fi
}

# Set up the user presets file: a regular file that includes the system
# presets if they include CMakePresets.json (so that git worktrees can copy it),
# otherwise a symbolic link to them. Only a symbolic link is ever replaced.
setup_presets() {
  src="scripts/cmake-presets/$1.json"
  dst="CMakeUserPresets.json"

  # Never modify a user presets file that is not a link
  if [ -e "${dst}" ] && [ ! -L "${dst}" ]; then
    if grep -qF "\"${src}\"" "${dst}"; then
      log debug "CMake preset already exists: ${dst} includes ${src}"
    elif [ -e "${src}" ]; then
      log warning "${PWD}/${dst} is not a symbolic link and does not include ${src}: remove it or add the include manually"
    fi
    return
  fi

  # Create preset if it doesn't exist
  if [ ! -f "${src}" ]; then
    log info "Creating user presets at ${src} . Please update this file for future configurations."
    cp "scripts/cmake-presets/_dev_.json" "${src}"
    git add "${src}" || log error "Could not stage presets"
  fi

  # Destination is either a link or doesn't exist, so we can safely replace it
  if grep -q '"${sourceDir}/CMakePresets.json"' "${src}"; then
    log info "Writing ${dst} to include ${src}"
    # Write to a temporary file so that an existing link's target is untouched
    printf '{\n  "version": 4,\n  "include": ["%s"]\n}\n' "${src}" > "${dst}.tmp"
    mv -f "${dst}.tmp" "${dst}"
  elif [ "$(readlink "${dst}" 2>/dev/null)" = "${src}" ]; then
    log debug "CMake preset already exists: ${dst} -> ${src}"
  else
    log info "Linking presets to ${dst}"
    ln -fs "${src}" "${dst}"
  fi
}

# Check if ccache is full and warn user
check_ccache_usage() {
  cache_stats=$(ccache --print-stats 2>/dev/null || printf '')
  current_kb=$(printf '%s\n' "${cache_stats}" | grep "^cache_size_kibibyte" | cut -f2)
  max_kb=$(printf '%s\n' "${cache_stats}" | grep "^max_cache_size_kibibyte" | cut -f2)

  # Ensure numeric
  case ${current_kb} in (""|*[!0-9]*) current_kb= ;; esac
  case ${max_kb} in (""|*[!0-9]*) max_kb= ;; esac

  if [ -n "${current_kb}" ] && [ -n "${max_kb}" ] && [ "${max_kb}" -gt 0 ]; then
    usage_percent=$((current_kb * 100 / max_kb))
    if [ "${usage_percent}" -gt 90 ]; then
      current_gb=$((current_kb / 1024 / 1024))
      max_gb=$((max_kb / 1024 / 1024))
      log warning "ccache is ${usage_percent}% full (${current_gb}/${max_gb} GiB)"
      log info "Consider increasing cache size with 'ccache -M <size>G' or clearing with 'ccache -C'"
    fi
  fi
}

# Find a command in PATH, suppressing error messages
find_command() {
  command -v "$1" 2>/dev/null || printf ""
}

# Auto-detect and configure ccache if available
setup_ccache() {
  CCACHE_PROGRAM="$(find_command ccache)"
  if [ -n "${CCACHE_PROGRAM}" ]; then
    log debug "Using ccache: ${CCACHE_PROGRAM}"
    check_ccache_usage
    # NOTE: CCACHE_PROGRAM is used by CMake via CMakePresets.json
    export CCACHE_PROGRAM
  fi
}

# Check if pre-commit hook is installed and install if missing
install_precommit_if_git() {
  if ! git_hook_path="$(git rev-parse --git-path hooks/pre-commit 2>/dev/null)"; then
    log debug "Not in a git repository, skipping pre-commit check"
    return 1
  fi
  log debug "Checking for pre-commit hooks at '${git_hook_path}'"

  if [ ! -f "${git_hook_path}" ]; then
    log info "Pre-commit hook not found"
    pre_commit_path=$(find_command "pre-commit")
    if [ -n "${pre_commit_path}" ]; then
      log info "Installing commit hooks using ${pre_commit_path}"
      "${pre_commit_path}" install --install-hooks
    else
      log warning "Pre-commit not found: install and add to your PATH"
    fi
  fi
  return 0
}

# Determine the RC file for the current shell
get_shell_rc_file() {
  shell_name=$(basename "${SHELL}")
  case "${shell_name}" in
    bash) printf '%s\n' "${HOME}/.bashrc" ;;
    zsh) printf '%s\n' "${HOME}/.zshrc" ;;
    ksh) printf '%s\n' "${HOME}/.kshrc" ;;
    *) log warning "Unknown shell: ${shell_name}"; printf '%s\n' "${HOME}/.bashrc" ;;
  esac
}

sentinel_marker_='celeritas-build-env'

# Check if sentinel marker exists in rc file
has_sentinel() {
  rc_file=$1
  if [ ! -f "${rc_file}" ]; then
    return 1
  fi
  grep -q "${sentinel_marker_}" "${rc_file}" 2>/dev/null
}

# Install environment sourcing to shell rc file
install_shell_env() {
  rc_file=$1

  if has_sentinel "${rc_file}"; then
    log debug "Skipping modification of ${rc_file}: sentinel exists"
    return 1
  fi

  log info "Installing environment sourcing to ${rc_file}"
  cat >> "${rc_file}" <<EOF
# >>> ${sentinel_marker_} >>>
load_system_env() {
  CELER_SOURCE_DIR="${CELER_SOURCE_DIR}"
  if [ -d "\${CELER_SOURCE_DIR}" ]; then
    . "\${CELER_SOURCE_DIR}/scripts/env/\$1.sh"
  fi
}
load_system_env "${SYSTEM_NAME}"
# <<< ${sentinel_marker_} <<<
EOF
}

#-----------------------------------------------------------------------------#
# Load preset argument first and check for help

if [ $# -eq 0 ] ; then
  _usage
  exit 1
fi

if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
  _usage
  _help
  exit 0
fi

NO_BUILD=false
if [ "$1" = "--no-build" ]; then
  shift
  if [ $# -eq 0 ]; then
    _usage
    exit 1
  fi
  NO_BUILD=true
fi

#-----------------------------------------------------------------------------#

# Determine the source directory from the build script
export CELER_SOURCE_DIR="$(cd "$(dirname "$0")"/.. && pwd)"

# Run everything from the Celeritas work tree
cd ${CELER_SOURCE_DIR}

# Determine system name, failing on an empty string
SYSTEM_NAME="$(fancy_hostname)"
if [ -z "${SYSTEM_NAME}" ]; then
  log error "Could not determine system name, needed for environment and presets"
  log info "Set CELER_HOSTNAME to manually specify"
  exit 1
fi

# Check whether cmake/pre-commit change from environment
OLD_CMAKE="$(find_command cmake)"
OLD_PRE_COMMIT="$(find_command pre-commit)"
OLD_XDG_CACHE_HOME="${XDG_CACHE_HOME}"

# Load environment paths using the system name
ENV_SCRIPT="$(get_system_env "${SYSTEM_NAME}")"
if [ -n "${ENV_SCRIPT}" ]; then
  printf "ENV_SCRIPT=%s\n" "${ENV_SCRIPT}"
  source_script "${ENV_SCRIPT}"
fi
if [ -n "${APPTAINER_NAME}" ]; then
  # Apptainer environment overrides system; but do this *after* the system
  # so that it can set up things like cache variable names
  APPTAINER_SYSTEM_NAME="${APPTAINER_NAME%%:*}"
  APPTAINER_ENV_SCRIPT="$(get_system_env "${APPTAINER_SYSTEM_NAME}")"
  if [ -n "${APPTAINER_ENV_SCRIPT}" ]; then
    log info "Overriding system ${SYSTEM_NAME} with apptainer ${APPTAINER_SYSTEM_NAME}"
    SYSTEM_NAME="${APPTAINER_SYSTEM_NAME}"
    source_script "${APPTAINER_ENV_SCRIPT}"
  else
    log warning "Inside apptainer ${APPTAINER_SYSTEM_NAME} but no env script exists"
  fi
fi
CMAKE="$(find_command cmake)"

# Check whether the environment changed
needs_env=false
if [ "$(find_command pre-commit)" != "${OLD_PRE_COMMIT}" ]; then
  log warning "Local environment script uses a different pre-commit than your \$PATH"
  needs_env=true
fi
if [ "${CMAKE}" != "${OLD_CMAKE}" ]; then
  log warning "Local environment script uses a different CMake than your \$PATH"
  log debug "Original: ${OLD_CMAKE}"
  log debug "Updated : ${CMAKE}"
  printf "CMAKE=%s\n" "${CMAKE}"
  needs_env=true
fi
if [ "${OLD_XDG_CACHE_HOME}" != "${XDG_CACHE_HOME}" ]; then
  log warning "Cache directory changed from XDG_CACHE_HOME=${OLD_XDG_CACHE_HOME} to ${XDG_CACHE_HOME}"
  needs_env=true
fi
if [ -n "${APPTAINER_SYSTEM_NAME}" ]; then
  needs_env=false
fi
if ${needs_env} && [ -n "${ENV_SCRIPT}" ]; then
  rc_file="$(get_shell_rc_file)"
  if install_shell_env "${rc_file}"; then
    needs_env=false
  fi
fi

# Set up user preset file
setup_presets "${SYSTEM_NAME}"

# Search for and probe ccache
setup_ccache

# Check arguments and give presets if missing
CMAKE_PRESET=$1
shift
if [ "${CMAKE_PRESET}" = "--list-presets" ] || [ "${CMAKE_PRESET}" = "-L" ]; then
  if [ -z "${CMAKE}" ]; then
    log error "cmake not found: cannot call --list-presets"
    exit 1
  fi
  if ! "${CMAKE}" --list-presets; then
    log error "CMake may be too old or JSON file may be broken"
    exit 1
  fi
  log info "Try using the '${SYSTEM_NAME}' or 'dev' presets ('base'), or 'default' if not"
  exit 0
fi

try_build() {
  log info "Configuring with --preset=${CMAKE_PRESET} --log-level=VERBOSE $@"
  if ! "${CMAKE}" --preset="${CMAKE_PRESET}" --log-level=VERBOSE "$@"; then
    log error "configuration failed: check configuration errors above"
    return 1
  fi
  if $NO_BUILD; then
    return 0
  fi
  log info "Building with --preset=${CMAKE_PRESET}"
  if ! "${CMAKE}" --build --preset="${CMAKE_PRESET}"; then
    log error "build failed: check configuration and build errors above"
    return 1
  fi
  log info "Testing with --preset=${CMAKE_PRESET} --timeout 15"
  if ! ctest --preset="${CMAKE_PRESET}" --timeout 15; then
    log warning "Celeritas built but some tests failed"
    log info "Ask the Celeritas team whether the failures indicate an actual error"
    log info "Provide the system configuration:"
    "${CMAKE}" --build --preset="${CMAKE_PRESET}" --target print-config
    RETCODE=1
  else
    log info "Celeritas was successfully built and tested for development!"
    RETCODE=0
  fi

  # Install precommit hooks even if tests fail
  install_precommit_if_git
  return $RETCODE
}

# Configure, build, and test
RETCODE=0
try_build "$@" || RETCODE=$?

if ${needs_env}; then
  log warning "Environment (cmake and/or pre-commit) differs from user"
  log info "Recommend sourcing ${ENV_SCRIPT} in ${rc_file}"
fi

exit $RETCODE
