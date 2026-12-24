#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Launch Claude Code from the apptainer image on ExCL with a chosen set of
# repositories.
#
# Usage: claude-excl.sh [-p PRIMARY] [-r REPO]... [--all] [--] [CLAUDE_ARGS...]
#   -p PRIMARY  Repository whose directory is the working directory: its
#               CLAUDE.md and .claude/ are the project settings (default:
#               celeritas)
#   -r REPO     Also make REPO available (repeatable); added to Claude with
#               --add-dir
#   --all       Make every repository in the list available and start in /work
#   --          End option parsing: everything else is passed to claude
#
# Repositories are listed one per line as NAME=PATH in
# ${CLAUDE_EXCL_ROOT:-~/claude}/repos.conf (blank lines and # comments are
# ignored). If the file is missing, "celeritas" is $CELER_SOURCE_DIR or
# ~/claude/celeritas. Each repo is bound read-write at /work/repos/NAME, and
# celeritas is also bound at /work/src. Worktrees belong in /work/wt/REPO/NAME
# (see claude-excl-worktree.sh), not in the repository directories.
#
# Examples:
#   claude-excl.sh                          # celeritas only
#   claude-excl.sh -p dune-perf -r celeritas
#   claude-excl.sh --all
#
# Recommended use: define in your .bashrc:
# ```
#  _claude_excl() {
#    APPTAINERENV_GH_TOKEN="$(cat "$HOME/.config/secrets/github_token")" \
#      "$HOME/claude/celeritas/scripts/dev/claude-excl.sh" "$@"
#  }
#  alias claude-excl=_claude_excl
# ```
# (A shell function named claude-excl is not POSIX compliant, hence the alias.)
#-----------------------------------------------------------------------------#

set -e

SCRIPT_DIR=$(dirname "$0")
ROOT=${CLAUDE_EXCL_ROOT:-$HOME/claude}

usage() {
  sed -n '/^# Usage:/,/^# Repositories/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

PRIMARY=celeritas
EXTRA=
ALL=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -p) PRIMARY=${2:?-p needs a repository name}; shift 2 ;;
    -r) EXTRA="$EXTRA ${2:?-r needs a repository name}"; shift 2 ;;
    --all) ALL=1; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done

# Repository list: NAME=PATH
REPOS_CONF="$ROOT/repos.conf"
if [ -f "$REPOS_CONF" ]; then
  REPOS=$(sed -e 's/#.*//' -e '/^[[:space:]]*$/d' "$REPOS_CONF")
else
  REPOS="celeritas=${CELER_SOURCE_DIR:-$HOME/claude/celeritas}"
fi

repo_path() {
  printf '%s\n' "$REPOS" | sed -n "s/^$1=//p" | head -1
}

# Warn if github token is missing
if [ -z "$APPTAINERENV_GH_TOKEN" ]; then
  echo "No APPTAINERENV_GH_TOKEN is set: claude cannot interact with github" >&2
fi

if [ "$ALL" = 1 ]; then
  WANT=$(printf '%s\n' "$REPOS" | cut -d= -f1 | tr '\n' ' ')
  PWD_IN=/work
else
  WANT="$PRIMARY$EXTRA"
  PWD_IN=/work/repos/$PRIMARY
fi

ADD_DIRS=
BINDS=
for name in $WANT; do
  path=$(repo_path "$name")
  if [ -z "$path" ] || ! [ -d "$path" ]; then
    echo "error: repository '$name' is not in $REPOS_CONF or has no directory" >&2
    exit 1
  fi
  BINDS="${BINDS:+$BINDS,}$path:/work/repos/$name"
  if [ "$name" = celeritas ]; then
    # Existing scripts, presets and skills expect /work/src
    BINDS="$BINDS,$path:/work/src"
    [ "$name" = "$PRIMARY" ] && [ "$ALL" = 0 ] && PWD_IN=/work/src
  fi
  if [ "$name" != "$PRIMARY" ] || [ "$ALL" = 1 ]; then
    ADD_DIRS="$ADD_DIRS --add-dir /work/repos/$name"
  fi
done

export APPTAINER_BIND="${APPTAINER_BIND:+$APPTAINER_BIND,}$BINDS"
export CLAUDE_EXCL_PWD=$PWD_IN

# Set hostname for script usage (scripts/build.sh selects scripts/env/*.sh)
export APPTAINERENV_CELER_HOSTNAME=claude-excl

# 'run' for the claude image invokes 'claude' with the arguments
# shellcheck disable=SC2086
exec "$SCRIPT_DIR/claude-excl-apptainer.sh" run $ADD_DIRS "$@"
