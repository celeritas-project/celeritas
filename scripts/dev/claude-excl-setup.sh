#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Install or update Claude Code for use with claude-excl-celer.sh on ExCL.
#
# Usage: claude-excl-setup.sh [--update]
#
# Claude Code is not part of the image: it is installed with npm into the
# persistent container home (~/claude/home), so it can be updated without
# rebuilding the image. All you need is the shared .sif and these scripts.
# Without options an existing install is left alone; --update updates it.
#
# To do any of this by hand (or run other programs in the image):
#   claude-excl-apptainer.sh --exec npm install -g @anthropic-ai/claude-code
#   claude-excl-apptainer.sh --exec npm update -g
#   claude-excl-apptainer.sh --shell
#-----------------------------------------------------------------------------#

set -e

self=$0
if command -v readlink >/dev/null 2>&1; then
  self=$(readlink -f "$0" 2>/dev/null || echo "$0")
fi
here=$(dirname "$self")

case $1 in
  --update) action=update ;;
  "") action=install ;;
  *)
    echo "usage: claude-excl-setup.sh [--update]" >&2
    exit 2
    ;;
esac

# The image sets NPM_CONFIG_PREFIX and the launcher passes the proxy, so npm
# installs into ~/claude/home/.local from inside the container.
if [ "$action" = update ]; then
  "$here/claude-excl-apptainer.sh" --exec \
    npm update -g @anthropic-ai/claude-code
else
  "$here/claude-excl-apptainer.sh" --exec sh -c '
    if [ -x "$HOME/.local/bin/claude" ]; then
      echo "Claude Code is already installed (use --update to update it)"
    else
      npm install -g @anthropic-ai/claude-code
    fi'
fi

cat <<EOF

Claude Code is ready. Next:
  1. Optionally export APPTAINERENV_GH_TOKEN so claude can use GitHub.
  2. Run: $here/claude-excl-celer.sh
     (see that script for a .bashrc alias) and log in when prompted.
EOF
