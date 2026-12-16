#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Launch Claude Code from the apptainer image on ExCL.
#
# Usage: claude-excl-celer.sh [CLAUDE_ARGS...]
#
# Before first use:
# - run claude-excl-setup.sh to install Claude Code into ~/claude/home
# - clone celeritas into ~/claude/celeritas or set CELER_SOURCE_DIR
#
# Arguments are forwarded to the containerized 'claude' executable via
# claude-excl-apptainer.sh .
#
# Additional mappings when running this script:
#   /work/src  $CELER_SOURCE_DIR (default: ~/claude/celeritas)
#
# Recommended use: define in your .bashrc:
# ```
#  _claude_celer() {
#    APPTAINERENV_GH_TOKEN="$(cat "$HOME/.config/secrets/github_token")" \
#      "$HOME/claude/celeritas/scripts/dev/claude-excl-celer.sh" "$@"
#  }
#  alias claude-celer=_claude_celer
# ```
# (A shell function named claude-celer is not POSIX compliant, hence the alias.)
#-----------------------------------------------------------------------------#

set -e

# Find the sibling script, even through a symlink
SCRIPT_DIR=$(dirname "$0")

CLAUDE_HOME="$ROOT/home"

# Warn if github token is missing
if [ "$MODE" = run ] && [ -z "$APPTAINERENV_GH_TOKEN" ]; then
  echo "No APPTAINERENV_GH_TOKEN is set: claude cannot interact with github" >&2
fi

# Bind celeritas
CLAUDE_SRC=${CELER_SOURCE_DIR:-$HOME/claude/celeritas}
if ! [ -d "$CLAUDE_SRC" ]; then
  echo "warning: no celeritas checkout at $CLAUDE_SRC: /work/src will NOT be bound"
else
  export APPTAINER_BIND="${APPTAINER_BIND:+$APPTAINER_BIND,}$CLAUDE_SRC:/work/src"
fi

# Set hostname for script usage
export APPTAINERENV_CELER_HOSTNAME=claude-excl


# Run for the claude image invokes 'claude' as an argument
exec "$SCRIPT_DIR/claude-excl-apptainer.sh" run "$@"
