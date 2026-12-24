#!/bin/sh
#-------------------------------- -*- sh -*- ---------------------------------#
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#-----------------------------------------------------------------------------#
# Run a program from the Claude Code apptainer image on ExCL.
#
# This is the only script that knows the apptainer flags and bind mounts:
# claude-excl-celer.sh (launch Claude Code) and claude-excl-setup.sh (install
# or update Claude Code) both call it.
#
# Usage: claude-excl-apptainer.sh COMMAND [ARGS...]
#   - COMMAND is passed to apptainer (exec, run, ...)
#   - image uses environment variable
#
# Directories (ExCL | container | notes):
#   ExCL                           | Container     | Notes
#   ------------------------------ | ------------- | -----
#   ~/claude/work                  | /work         | workspace: .claude, skills
#   ~/claude/wt                    | /work/wt      | worktrees: wt/REPO/NAME
#   /scratch/$USER/claude/build    | /work/build   | build tree
#   ~/claude/install               | /work/install | Celeritas install
#   ~/claude/run                   | /work/run     | runtime files
#   ~/claude/home                  | /home/claude  | Claude Code install, login, settings
#   ~/claude/ccache                | /ccache       | compiler cache
#   /scratch/$USER/claude/cache    | /cache        | XDG cache
#   /scratch/$USER/claude/scratch  | /scratch      | Claude Code scratchpad
#   $TMPDIR/$USER/claude.XXXXXXXX  | /tmp          | new for each launch
#
# "~/claude" can be changed with CLAUDE_EXCL_ROOT, and "/scratch/$USER" with
# SCRATCHDIR.
#
# Variables that control this script:
#   CLAUDE_EXCL_IMAGE  Image to run (default: the shared notex image)
#   CLAUDE_EXCL_ROOT   Persistent root (default: ~/claude)
#
# Environment forwarded to the apptainer:
#   https_proxy        Required: the proxy, forwarded to the container as both
#                      https_proxy and HTTPS_PROXY (e.g. for npm)
#   SLURM_CPUS_ON_NODE CPUs available to the session (default: the CPUs of
#                      this user's job on this host, per squeue)
#   SLURM_GPUS_ON_NODE Same for GPUs: forwarded to apptainer
#   CLAUDE_EXCL_PWD    Working directory inside the container (default /work)
#
# The container sets CELER_BUILD_ROOT and CELER_INSTALL_ROOT, used by the
# claude-excl CMake presets to name build and install directories.
#
# Environment variables that affect apptainer:
#   APPTAINERENV_X     Environment variables forwarded to apptainer:
#                      recommended to forward GH_TOKEN
#   APPTAINER_BIND     Additional directories to bind


set -e

# Construct usage by processing the comments above
usage() {
  sed -n '/^# Usage:/,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

# Add a path to the comma-separated Apptainer bind list.
_bind() {
  APPTAINER_BIND=${APPTAINER_BIND:+$APPTAINER_BIND,}$1
}

# Add a read-only bind for a path that has the same name in the container.
_bind_ro() {
  _bind "$1:$1:ro"
}

if [ "$#" -eq 0 ]; then
  usage
  exit 2
fi
if [ "$1" = --help ]; then
  usage
  exit 0
fi
case "$1" in
  -* )
    echo "error: first argument must be an apptainer command" >&2
    exit 2
    ;;
esac
APP_COMMAND=$1
shift

IMAGE=${CLAUDE_EXCL_IMAGE:-/auto/projects/apptainer/claude-code-notex.sif}
ROOT=${CLAUDE_EXCL_ROOT:-$HOME/claude}

CLAUDE_HOME="$ROOT/home"

if ! [ -d "$CLAUDE_HOME" ]; then
  echo "error: $CLAUDE_HOME does not exist: run claude-excl-setup.sh" >&2
  exit 1
fi

if [ -z "$https_proxy" ]; then
  echo "error: https_proxy is not set (needed by the container for npm, git)" >&2
  exit 1
fi

if ! [ -r "$IMAGE" ]; then
  echo "error: cannot read image $IMAGE" >&2
  echo "(set CLAUDE_EXCL_IMAGE to use a different image)" >&2
  exit 1
fi

# Persistent directories
CLAUDE_CCACHE="$ROOT/ccache"
CLAUDE_INSTALL="$ROOT/install"
CLAUDE_RUN="$ROOT/run"
CLAUDE_WORK="$ROOT/work"
CLAUDE_WT="$ROOT/wt"

# Scratch directories
SCRATCHDIR=${SCRATCHDIR:-/scratch/$USER}
if ! [ -d "$SCRATCHDIR" ]; then
  mkdir -p "$SCRATCHDIR"
  chmod 700 "$SCRATCHDIR"
fi
CLAUDE_CACHE="$SCRATCHDIR/claude/cache"
CLAUDE_BUILD="$SCRATCHDIR/claude/build"
CLAUDE_SCRATCH="$SCRATCHDIR/claude/scratch"

for d in "$CLAUDE_CCACHE" "$CLAUDE_INSTALL" "$CLAUDE_RUN" "$CLAUDE_WORK" "$CLAUDE_WT" "$CLAUDE_CACHE" "$CLAUDE_BUILD" "$CLAUDE_SCRATCH"; do
  if ! [ -d "$d" ]; then
    echo "Creating $d" >&2
    mkdir -p "$d"
  fi
done

# Temporary directory
TMPBASE="${TMPDIR:-/tmp}/$USER"
mkdir -p "$TMPBASE"
CLAUDE_TMP="$(mktemp -d "$TMPBASE/claude.XXXXXXXX")"

# CPU availability: reuse the environment or look up this user's job here
if [ -z "$SLURM_CPUS_ON_NODE" ]; then
  SLURM_CPUS_ON_NODE=$(squeue --me -h -w "$(hostname -s)" -o %C 2>/dev/null \
    | head -1)
fi

# GPU availability and argument setup
_GPU_ARG=
if [ -n "$SLURM_GPUS_ON_NODE" ]; then
  if [ -e /dev/nvidiactl ] || [ -e /dev/nvidia0 ]; then
    _GPU_ARG=--nv
  elif [ -e /dev/kfd ] && [ -d /dev/dri ]; then
    _GPU_ARG=--rocm
  else
    echo "warning: GPUs requested but no NVIDIA or AMD device was found" >&2
  fi
fi

# Forward environment from host
export APPTAINERENV_https_proxy=$https_proxy
export APPTAINERENV_HTTPS_PROXY=$https_proxy
export APPTAINERENV_SLURM_CPUS_ON_NODE=$SLURM_CPUS_ON_NODE
export APPTAINERENV_SLURM_GPUS_ON_NODE=$SLURM_GPUS_ON_NODE

# Set up bind directories
export APPTAINERENV_XDG_CACHE_HOME=/cache
_bind "$CLAUDE_CACHE:/cache"
export APPTAINERENV_CCACHE_DIR=/ccache
_bind "$CLAUDE_CCACHE:/ccache"
export APPTAINERENV_CLAUDE_CODE_TMPDIR=/scratch
_bind "$CLAUDE_SCRATCH:/scratch"

_bind "$CLAUDE_TMP:/tmp"
# The workspace must be bound before anything nested inside /work, so prepend
# it to any binds (e.g. repositories) requested by the calling script
APPTAINER_BIND="$CLAUDE_WORK:/work${APPTAINER_BIND:+,$APPTAINER_BIND}"
export APPTAINERENV_CELER_BUILD_ROOT=/work/build
export APPTAINERENV_CELER_INSTALL_ROOT=/work/install
_bind "$CLAUDE_WT:/work/wt"
_bind "$CLAUDE_RUN:/work/run"
_bind "$CLAUDE_BUILD:/work/build"
_bind "$CLAUDE_INSTALL:/work/install"
_bind_ro /auto/projects/celeritas/data
_bind_ro /auto/projects/celeritas/opt
_bind_ro /auto/projects/celeritas/view
_bind_ro /auto/projects/celeritas/environments
_bind_ro /auto/software/swtree

# Provide SLURM access
_bind_ro /etc/slurm
_bind_ro /var/run/munge

export APPTAINER_BIND

set -x
exec apptainer "$APP_COMMAND" $_GPU_ARG --containall --cleanenv \
  --home "$CLAUDE_HOME:/home/claude" \
  --pwd "${CLAUDE_EXCL_PWD:-/work}" \
  "$IMAGE" "$@"
