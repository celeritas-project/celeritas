#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Launch Claude Code from the apptainer image on ExCL, with celeritas as the
# primary repository.
#
# Usage: claude-excl-celer.sh [CLAUDE_ARGS...]
#
# This is shorthand for 'claude-excl.sh -p celeritas -- [CLAUDE_ARGS...]': see
# that script for choosing other primary repositories (dune-perf, regression)
# or making several available.
#
# Before first use:
# - run claude-excl-setup.sh to install Claude Code into ~/claude/home
# - clone celeritas into ~/claude/celeritas or set CELER_SOURCE_DIR
#-----------------------------------------------------------------------------#

set -e

SCRIPT_DIR=$(dirname "$0")
exec "$SCRIPT_DIR/claude-excl.sh" -p celeritas -- "$@"
