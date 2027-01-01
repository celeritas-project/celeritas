#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Usage: claude-excl-setup.sh
#
# Install or update Claude Code for use with claude-excl-celer.sh on ExCL.
#-----------------------------------------------------------------------------#

set -e

SCRIPT_DIR=$(dirname "$0")

# Persistent directories
CLAUDE_HOME="${CLAUDE_EXCL_ROOT:-$HOME/claude}/home"
if ! [ -d "$CLAUDE_HOME" ]; then
  echo "Creating $CLAUDE_HOME" >&2
  mkdir -p "$CLAUDE_HOME"
fi

# Workspace (/work: .claude, skills) and worktrees (/work/wt)
for _d in "${CLAUDE_EXCL_ROOT:-$HOME/claude}/work" "${CLAUDE_EXCL_ROOT:-$HOME/claude}/wt"; do
  [ -d "$_d" ] || mkdir -p "$_d"
done

# Login shells reset PATH from /etc/profile: restore the user-install dir
if ! [ -e "$CLAUDE_HOME/.profile" ]; then
  printf '%s\n' 'export PATH="$HOME/.local/bin:$PATH"' > "$CLAUDE_HOME/.profile"
fi

exec "$SCRIPT_DIR/claude-excl-apptainer.sh" exec sh -c '
  if [ -x "$HOME/.local/bin/claude" ]; then
    _cmd=update
  else
    _cmd=install
  fi
  set -x
  npm $_cmd -g @anthropic-ai/claude-code
  '
