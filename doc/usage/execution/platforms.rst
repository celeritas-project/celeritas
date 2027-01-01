.. Copyright Celeritas contributors: see top-level COPYRIGHT file for details
.. SPDX-License-Identifier: CC-BY-4.0

.. highlight:: none

.. _platforms:

Platforms
=========

This section collects setup notes for systems that several Celeritas developers
and users share. Each platform has an environment file in
:file:`scripts/env/{system}.sh` and (optionally) CMake user presets in
:file:`scripts/cmake-presets/{system}.json` that are loaded automatically by
the :ref:`build_script`.

.. _platform_excl:

ORNL ExCL
---------

The `Experimental Computing Laboratory <ExCL_>`_ (ExCL) at Oak Ridge National
Laboratory provides shared systems with NVIDIA and AMD GPUs, scheduled with
Slurm. See the ExCL documentation for the current hardware.

Building
^^^^^^^^

Select the Celeritas environment by hostname or by setting ``CELER_HOSTNAME``:
:file:`scripts/build.sh` then sources the matching file in
:file:`scripts/env` (for example :file:`milan2.sh`, which builds on the shared
:file:`excl.sh`) and includes the CMake presets of the same name. See :ref:`apptainer_env` for running the Fermilab AlmaLinux 9
container on ExCL with ``--nv`` for CUDA.

Compute resources are allocated per job: use the number of CPUs given to your
Slurm job (``SLURM_CPUS_ON_NODE``), not the number of CPUs on the node, when
choosing build parallelism, and check that the GPU is idle (``nvidia-smi``)
before taking performance measurements.

.. _platform_excl_claude:

Using Claude Code on ExCL
^^^^^^^^^^^^^^^^^^^^^^^^^

Celeritas includes scripts for running `Claude Code`_ inside an Apptainer_
image on ExCL, so that an AI assistant can build, test, and benchmark the code
with limited access to the rest of the system. The scripts live in
:file:`scripts/dev` and share one definition of the bind mounts
(:file:`claude-excl-apptainer.sh`).

.. _Claude Code: https://claude.com/claude-code

.. note::

   Follow the :file:`AGENTS.md` instructions in the repository root for any
   contribution created with an AI assistant, including the commit trailers
   and the disclosure required in pull requests and comments.

**One-time setup:**

1. Clone Celeritas into :file:`~/claude/celeritas` (or set
   ``CELER_SOURCE_DIR``), then run :file:`claude-excl-setup.sh` to create the
   persistent directories and install Claude Code into :file:`~/claude/home`.
2. Set ``https_proxy`` (required for npm and git inside the container).
3. Optionally forward a GitHub token as ``APPTAINERENV_GH_TOKEN``; without it
   the assistant cannot use GitHub. The comment block in
   :file:`claude-excl.sh` shows a shell alias that does this.

**Launching:**

.. code::

   $ scripts/dev/claude-excl.sh                          # celeritas only
   $ scripts/dev/claude-excl.sh -p dune-perf -r celeritas
   $ scripts/dev/claude-excl.sh --all

The ``-p`` option selects the *primary* repository: Claude starts in its
directory, so its :file:`CLAUDE.md` and :file:`.claude/` settings apply.
Repositories named with ``-r`` (or all of them, with ``--all``) are made
available as additional directories. The repositories are listed as
``name=path`` lines in :file:`~/claude/repos.conf`.
:file:`claude-excl-celer.sh` is shorthand for ``-p celeritas``.

**Directory layout inside the container:**

.. list-table::
   :header-rows: 1

   * - Container path
     - Host path
     - Purpose
   * - :file:`/work`
     - :file:`~/claude/work`
     - Writable workspace: cross-repository ``.claude`` settings and skills
   * - :file:`/work/src`, :file:`/work/repos/{name}`
     - the repository checkouts
     - Main checkouts: keep them for pulling and reading
   * - :file:`/work/wt/{repo}/{name}`
     - :file:`~/claude/wt`
     - Git worktrees, one per task or session
   * - :file:`/work/build`
     - :file:`/scratch/$USER/claude/build`
     - Build trees (local scratch, purgeable)
   * - :file:`/work/install`
     - :file:`~/claude/install`
     - Celeritas installations
   * - :file:`/work/run`
     - :file:`~/claude/run`
     - Runtime files and benchmark results
   * - :file:`/ccache`, :file:`/cache`
     - :file:`~/claude/ccache`, scratch
     - Compiler and XDG caches

The ``/auto/projects/celeritas`` data, environment, and software views are
mounted read-only. The container is started with ``--containall``, so nothing
outside these mounts is visible. Set ``CLAUDE_EXCL_ROOT`` and ``SCRATCHDIR``
to move the persistent and scratch roots.

**Worktrees and multiple sessions.** Several sessions should not share one
checkout. Create a worktree for each task, from inside the container:

.. code::

   $ scripts/dev/claude-excl-worktree.sh celeritas pr2763            # fetch PR
   $ scripts/dev/claude-excl-worktree.sh celeritas my-fix HEAD release-orange-cuda

The helper reuses an existing worktree, never deletes anything, and prints the
build, install, and run paths. Because the worktrees record container paths in
their :file:`.git` files, run ``git`` commands on them inside the container.

**Build presets.** The ``claude-excl`` presets
(:file:`scripts/cmake-presets/claude-excl.json`) place build and install trees
at :file:`$CELER_BUILD_ROOT/celeritas/{worktree}-{preset}` and
:file:`$CELER_INSTALL_ROOT/celeritas/{worktree}-{preset}`, where
``CELER_WT_NAME`` defaults to the checkout's directory name (``main`` for
:file:`/work/src`).
:file:`scripts/env/claude-excl.sh` sets these defaults, selects the compiler,
and configures ccache. Source one of the view environment scripts
(:file:`/auto/projects/celeritas/environments/scripts/dunesw-{cuda,hip}-env.sh`)
first, then build with the :ref:`build_script`.
If no GPU is visible the environment script sets ``CELER_DISABLE_DEVICE``, so
launch under a Slurm job with GPUs (the container uses ``--nv`` or ``--rocm``
automatically when ``SLURM_GPUS_ON_NODE`` is set).

.. _platform_perlmutter:

NERSC Perlmutter
----------------

.. todo:: Document the Perlmutter_ setup: the Spack environment expected by
   :file:`scripts/env/perlmutter.sh`, CUDA and GPU allocations, the build
   presets, and the batch scripts used for performance runs.

.. _platform_fnal_el9:

Fermilab AlmaLinux 9 container
------------------------------

.. todo:: Document the ``fnal-dev-el9`` Apptainer_ image workflow beyond
   :ref:`apptainer_env`: launching on Fermilab and non-Fermilab systems,
   :file:`scripts/env/fnal-dev-el9.sh`, setting up LArSoft and DUNE, and
   building Celeritas with the dunesw Spack view.

.. _ExCL: https://docs.excl.ornl.gov
.. _Perlmutter: https://docs.nersc.gov/systems/perlmutter/
.. _Apptainer: https://apptainer.org/docs/user/main/quick_start.html
