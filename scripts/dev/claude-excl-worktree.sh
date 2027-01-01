#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Create a git worktree under /work/wt and print its build/install/run paths.
# Run inside the claude-excl container (paths are the container's).
#
# Usage: claude-excl-worktree.sh REPO NAME [REF] [PRESET]
#   REPO    celeritas or dune-perf (repository bound at /work/repos/REPO)
#   NAME    worktree name, e.g. "optical-fix" or "pr2763"
#   REF     commit, branch, or tag (default: HEAD of the repo); for a name of
#           the form prNNNN with no REF, fetches origin pull/NNNN/head
#   PRESET  celeritas only: if given, run scripts/build.sh PRESET in the new
#           worktree (configure + build, per the preset)
#
# Worktrees are detached at REF. Naming rule for all trees:
#   /work/wt/REPO/NAME
#   /work/build/REPO/NAME-PRESET
#   /work/install/REPO/NAME-PRESET
#   /work/run/REPO/NAME-PRESET   (benchmark results)
# Existing worktrees are reused, and nothing is ever deleted.
#-----------------------------------------------------------------------------#

set -e

usage() {
  sed -n '/^# Usage:/,/^# Existing/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

if [ "$#" -lt 2 ] || [ "$1" = -h ] || [ "$1" = --help ]; then
  usage
  [ "$1" = -h ] || [ "$1" = --help ] && exit 0
  exit 2
fi

REPO=$1
NAME=$2
REF=$3
PRESET=$4

case "$REPO" in
  celeritas) REPO_DIR=/work/src ;;
  *) REPO_DIR=/work/repos/$REPO ;;
esac
if ! [ -d "$REPO_DIR/.git" ] && ! [ -f "$REPO_DIR/.git" ]; then
  echo "error: $REPO_DIR is not a git checkout: launch with -r $REPO" >&2
  exit 1
fi
case "$NAME" in
  */*|.*|"") echo "error: invalid worktree name '$NAME'" >&2; exit 2 ;;
esac

WT=/work/wt/$REPO/$NAME
if [ -e "$WT" ]; then
  echo "Reusing existing worktree $WT" >&2
else
  if [ -z "$REF" ]; then
    case "$NAME" in
      pr[0-9]*)
        echo "Fetching pull request ${NAME#pr}" >&2
        git -C "$REPO_DIR" fetch origin "pull/${NAME#pr}/head"
        REF=FETCH_HEAD
        ;;
      *) REF=HEAD ;;
    esac
  fi
  mkdir -p "/work/wt/$REPO"
  git -C "$REPO_DIR" worktree add --detach "$WT" "$REF"
fi

if [ -n "$PRESET" ]; then
  if [ "$REPO" != celeritas ]; then
    echo "error: PRESET is only supported for celeritas" >&2
    exit 2
  fi
  # build.sh sources scripts/env/$CELER_HOSTNAME.sh and writes
  # CMakeUserPresets.json, which a plain 'git worktree add' lacks. A lock
  # keeps two sessions from configuring the same build dir.
  LOCK=/work/build/.lock-celeritas-$NAME-$PRESET
  if ! mkdir "$LOCK" 2>/dev/null; then
    echo "error: $LOCK exists: another session is building it (remove if stale)" >&2
    exit 1
  fi
  trap 'rmdir "$LOCK"' EXIT
  (cd "$WT" && CELER_WT_NAME=$NAME ./scripts/build.sh "$PRESET")
fi

cat <<PATHS
worktree: $WT
build:    /work/build/$REPO/$NAME-<preset>
install:  /work/install/$REPO/$NAME-<preset>
run:      /work/run/$REPO/$NAME-<preset>
PATHS
