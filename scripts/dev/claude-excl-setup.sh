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

exec "$SCRIPT_DIR/claude-excl-apptainer.sh" exec sh -c '
  if [ -x "$HOME/.local/bin/claude" ]; then
    npm update -g @anthropic-ai/claude-code
  else
    npm install -g @anthropic-ai/claude-code
  fi'
