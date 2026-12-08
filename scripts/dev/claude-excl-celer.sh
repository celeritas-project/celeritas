#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Launch Claude Code from the apptainer image on ExCL.
#
# Usage: claude-excl-celer.sh [--nv | --no-nv] [CLAUDE_ARGS...]
#
# Arguments are forwarded to the containerized 'claude' executable. A leading
# --nv exposes the GPU (off by default; see claude-excl-apptainer.sh).
#
# First time: run claude-excl-setup.sh to install Claude Code into
# ~/claude/home. To run something else in the image (a shell, or a manual
# `npm update -g`), use claude-excl-apptainer.sh --shell / --exec. That script
# also documents the container directories and how they map onto ExCL:
#   /work/src     | ~/claude/celeritas (or $CELER_SOURCE_DIR)
#   /work/build   | /scratch/$USER/claude/build
#   /work/install | ~/claude/install
#   /work/run     | ~/claude/run
#
# Recommended use: define in your .bashrc:
# ```
#  _claude_celer() {
#    APPTAINERENV_GH_TOKEN="$(cat "$HOME/.config/secrets/github_token")" \
#      "$HOME/claude/celeritas/scripts/dev/claude-excl-celer.sh" "$@"
#  }
#  alias claude-celer=_claude_celer
# ```
# (A shell function named claude-celer is not POSIX, hence the alias.)
#-----------------------------------------------------------------------------#

set -e

# Find the sibling script, even through a symlink
self=$0
if command -v readlink >/dev/null 2>&1; then
  self=$(readlink -f "$0" 2>/dev/null || echo "$0")
fi
here=$(dirname "$self")

case $1 in
  --nv | --no-nv)
    nv=$1
    shift
    ;;
  *) nv= ;;
esac

# shellcheck disable=SC2086  # $nv is a single option or empty
exec "$here/claude-excl-apptainer.sh" $nv --run "$@"
