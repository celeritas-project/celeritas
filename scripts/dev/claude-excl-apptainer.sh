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
# Usage:
#   claude-excl-apptainer.sh [--nv | --no-nv] --run [CLAUDE_ARGS...]
#   claude-excl-apptainer.sh [--nv | --no-nv] --shell [BASH_ARGS...]
#   claude-excl-apptainer.sh [--nv | --no-nv] --exec CMD [ARGS...]
#
#   --run     Run the image's runscript (Claude Code).
#   --shell   Open a login shell in the image.
#   --exec    Run any program in the image, e.g. `--exec npm update -g`.
#   --nv      Expose the host's NVIDIA GPU (apptainer --nv). Off by default:
#             it can shadow spack libraries (e.g. OpenSSL) and break linking.
#   --no-nv   Force --nv off even if CLAUDE_EXCL_NV=1.
#
# Directories (inside the container | on the ExCL host):
#   /work/src     | $CELER_SOURCE_DIR (default: ~/claude/celeritas)
#   /work/build   | /scratch/$USER/claude/build
#   /work/install | ~/claude/install
#   /work/run     | ~/claude/run
#   /home/claude  | ~/claude/home (Claude Code install, login, settings)
#   /ccache       | ~/claude/ccache
#   /cache        | /scratch/$USER/claude/cache
#   /scratch      | /scratch/$USER/claude/scratch (Claude Code scratchpad)
#   /tmp          | $TMPDIR/$USER/claude.XXXXXXXX (new for each launch)
# "~/claude" can be moved with CLAUDE_EXCL_ROOT, and "/scratch/$USER" with
# SCRATCHDIR.
#
# Environment:
#   CLAUDE_EXCL_IMAGE  Image to run (default: the shared notex image)
#   CLAUDE_EXCL_ROOT   Persistent root (default: ~/claude)
#   CLAUDE_EXCL_NV     Set to 1 to default to --nv
#   https_proxy        Required: the proxy, forwarded to the container as both
#                      https_proxy and HTTPS_PROXY (e.g. for npm)
#   CELER_SOURCE_DIR   Celeritas source tree mounted at /work/src
#   SLURM_CPUS_ON_NODE CPUs available to the session (default: the CPUs of
#                      this user's job on this host, per squeue)
#   APPTAINERENV_GH_TOKEN  GitHub token, forwarded to the container (set it
#                      in the environment rather than as a flag so it does not
#                      show up in the process list)
#-----------------------------------------------------------------------------#

set -e

usage() {
  sed -n '/^# Usage:/,/^#   --no-nv/p' "$0" | sed 's/^# \{0,1\}//'
}

IMAGE=${CLAUDE_EXCL_IMAGE:-/auto/projects/apptainer/claude-code-notex.sif}
ROOT=${CLAUDE_EXCL_ROOT:-$HOME/claude}
USER=${USER:-$(id -un)}
NV=${CLAUDE_EXCL_NV:-0}
# Days after which an untouched /tmp directory from an old session is removed
PRUNE_DAYS=30

# Parse launcher options: everything after the mode is the command
MODE=
while [ $# -gt 0 ]; do
  case $1 in
    --nv) NV=1; shift ;;
    --no-nv) NV=0; shift ;;
    --run | --shell | --exec) MODE=${1#--}; shift; break ;;
    -h | --help) usage; exit 0 ;;
    *)
      echo "error: unknown option '$1' (expected --run, --shell or --exec)" >&2
      usage >&2
      exit 2
      ;;
  esac
done
if [ -z "$MODE" ]; then
  usage >&2
  exit 2
fi
if [ "$MODE" = exec ] && [ $# -eq 0 ]; then
  echo "error: --exec needs a command" >&2
  exit 2
fi

if [ -z "$https_proxy" ]; then
  echo "error: https_proxy is not set (needed by the container for npm, git)" >&2
  exit 1
fi
export APPTAINERENV_https_proxy=$https_proxy
export APPTAINERENV_HTTPS_PROXY=$https_proxy

if ! [ -r "$IMAGE" ]; then
  echo "error: cannot read image $IMAGE" >&2
  echo "(set CLAUDE_EXCL_IMAGE to use a different image)" >&2
  exit 1
fi

# Celeritas source: required to run Claude, optional for setup and shells
CLAUDE_SRC=${CELER_SOURCE_DIR:-$ROOT/celeritas}
if ! [ -d "$CLAUDE_SRC" ]; then
  case $MODE in
    run)
      echo "error: celeritas source '$CLAUDE_SRC' is not a directory" >&2
      echo "(clone celeritas there or set CELER_SOURCE_DIR)" >&2
      exit 1
      ;;
    shell) echo "warning: no source at '$CLAUDE_SRC': /work/src not mounted" >&2 ;;
  esac
  CLAUDE_SRC=
fi

# Persistent directories
CLAUDE_HOME="$ROOT/home"
CLAUDE_CCACHE="$ROOT/ccache"
CLAUDE_INSTALL="$ROOT/install"
CLAUDE_RUN="$ROOT/run"
for d in "$CLAUDE_HOME" "$CLAUDE_CCACHE" "$CLAUDE_INSTALL" "$CLAUDE_RUN"; do
  if ! [ -d "$d" ]; then
    echo "Creating $d" >&2
    mkdir -p "$d"
  fi
done

# Login shells reset PATH from /etc/profile: restore the user-install dir
if ! [ -e "$CLAUDE_HOME/.profile" ]; then
  printf '%s\n' 'export PATH="$HOME/.local/bin:$PATH"' > "$CLAUDE_HOME/.profile"
fi

# Scratch directories
SCRATCHDIR=${SCRATCHDIR:-/scratch/$USER}
if ! [ -d "$SCRATCHDIR" ]; then
  mkdir -p "$SCRATCHDIR"
  chmod 700 "$SCRATCHDIR"
fi
CLAUDE_CACHE="$SCRATCHDIR/claude/cache"
CLAUDE_BUILD="$SCRATCHDIR/claude/build"
CLAUDE_SCRATCH="$SCRATCHDIR/claude/scratch"
mkdir -p "$CLAUDE_CACHE" "$CLAUDE_BUILD" "$CLAUDE_SCRATCH"

# Temporary directory (one per launch, removed once idle for a while)
TMPBASE="${TMPDIR:-/tmp}/$USER"
mkdir -p "$TMPBASE"
CLAUDE_TMP="$(mktemp -d "$TMPBASE/claude.XXXXXXXX")"
(
  for d in "$TMPBASE"/claude.*; do
    [ -d "$d" ] && [ "$d" != "$CLAUDE_TMP" ] || continue
    # Only remove if nothing inside was modified recently
    if [ -z "$(find "$d" -mtime -"$PRUNE_DAYS" -print -quit 2>/dev/null)" ]; then
      nice -n 19 rm -rf "$d"
    fi
  done
) >/dev/null 2>&1 &

if [ "$MODE" = run ] && [ -z "$APPTAINERENV_GH_TOKEN" ]; then
  echo "No APPTAINERENV_GH_TOKEN is set: claude cannot interact with github" >&2
fi
if [ "$NV" = 1 ]; then
  echo "note: --nv is on; GPU libraries may shadow spack libs (e.g. OpenSSL)" >&2
fi

# CPU availability: reuse the environment or look up this user's job here
if [ -z "$SLURM_CPUS_ON_NODE" ]; then
  SLURM_CPUS_ON_NODE=$(squeue --me -h -w "$(hostname -s)" -o %C 2>/dev/null \
    | head -1)
fi

# Build the apptainer command line in the positional parameters. The command
# to run is already there; flags are appended after it and then everything
# before the command is rotated to the front of the list.
case $MODE in
  run) SUBCMD=run ;;
  shell) SUBCMD=exec; set -- bash -l "$@" ;;
  exec) SUBCMD=exec ;;
esac
NCMD=$#

# Print a read-only bind argument for a path that has the same name on the host
ro_path() {
  printf "%s:%s:ro" "$1" "$1"
}

[ "$NV" = 1 ] && set -- "$@" --nv
set -- "$@" --containall --cleanenv \
  --env CELER_HOSTNAME=claude-excl \
  --env XDG_CACHE_HOME=/cache --bind "$CLAUDE_CACHE:/cache" \
  --env CCACHE_DIR=/ccache --bind "$CLAUDE_CCACHE:/ccache" \
  --env CLAUDE_CODE_TMPDIR=/scratch --bind "$CLAUDE_SCRATCH:/scratch" \
  --home "$CLAUDE_HOME:/home/claude" \
  --pwd /work \
  --bind "$CLAUDE_TMP:/tmp" \
  --bind "$CLAUDE_RUN:/work/run" \
  --bind "$CLAUDE_BUILD:/work/build" \
  --bind "$CLAUDE_INSTALL:/work/install" \
  --bind "$(ro_path /auto/projects/celeritas/data)" \
  --bind "$(ro_path /auto/projects/celeritas/opt)" \
  --bind "$(ro_path /auto/projects/celeritas/view)" \
  --bind "$(ro_path /auto/projects/celeritas/environments/scripts)" \
  --bind "$(ro_path /auto/software/swtree)" \
  --bind "$(ro_path /etc/slurm)" \
  --bind "$(ro_path /var/run/munge)"
[ -n "$CLAUDE_SRC" ] && set -- "$@" --bind "$CLAUDE_SRC:/work/src"
[ -n "$SLURM_CPUS_ON_NODE" ] \
  && set -- "$@" --env "SLURM_CPUS_ON_NODE=$SLURM_CPUS_ON_NODE"
set -- "$@" "$IMAGE"

# Rotate the command (the first NCMD entries) to the end
while [ "$NCMD" -gt 0 ]; do
  set -- "$@" "$1"
  shift
  NCMD=$((NCMD - 1))
done

exec apptainer "$SUBCMD" "$@"
