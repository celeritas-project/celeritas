---
name: test-import-data
description: 'Add or update hardcoded Geant4 physics data (processes, msc models, particles) used by the FourSteelSlabsTestBase unit test harness, by exporting from Geant4 and generating C++.'
argument-hint: 'Describe the physics to add (e.g. muon multiple scattering)'
---

# Updating the hardcoded test physics data

`test/celeritas/FourSteelSlabsData.cc` holds an `ImportData` for the
four-steel-slabs problem that `FourSteelSlabsTestBase` shares (cached) across
unit tests. Everything between `// BEGIN GENERATED` and `// END GENERATED` is
produced by a script; never edit it by hand. The only supported way to change
the physics is to change the Geant4 options, re-export, and regenerate.

The data come from the *reference physics* version of Geant4 (see
`is_reference_phys` in `test/Test.hh`), currently 11.3.2. Export with that
version so that the data and the reference test results stay consistent.

## Requirements

- A build with Geant4 and ROOT (e.g. `reldeb-orange-nodevice`, not release),
  with `celer-export-geant` built, using Geant4 11.3.2. Use the
  environment/preset described in the `configure-local` skill.
- Python 3.12 or later (standard library only).

## Procedure

1. Only when adding or changing physics: edit the Geant4 physics options in
   `test/celeritas/data/four-steel-slabs.geant.json`. (To merely change the
   trimming or formatting, skip to step 2 or reuse a previous export.) Field names are those of
   `GeantPhysicsOptions` (`src/celeritas/ext/GeantPhysicsOptions.hh`); the
   `muon` block is `GeantMuonPhysicsOptions`.
2. Export from Geant4 without the file-based reader data (Seltzer-Berger,
   Livermore, ...), which tests load on demand via `setup::physics_from`:
   ```
   celer-export-geant test/geocel/data/four-steel-slabs.gdml \
     test/celeritas/data/four-steel-slabs.geant.json $TMP/data.root --no-reader-data
   ```
3. Dump the ROOT file as JSON. Run from the source directory with
   `libceleritas` on the library path:
   ```
   root -l -b -q 'scripts/dev/dump_import_data.C("'$TMP'/data.root","'$TMP'/data.json")'
   ```
4. Regenerate the C++:
   ```
   python3 scripts/dev/gen-import-data.py $TMP/data.json test/celeritas/FourSteelSlabsData.cc
   ```
   The script writes floats with six significant digits (`%.5e`, trailing
   zeros stripped): test data need not reproduce Geant4 exactly.
   Check that the diff only contains what you intended to change. If you
   need a different thinning policy, change the script (constants at the top,
   `resample`, `clip_wentzel`), not the generated code.
5. Add new process/model names to the tests that count or list them
   (`ext/RootImporter.test.cc` process count, `em/WentzelVIMsc.test.cc`,
   `phys/ProcessBuilder.test.cc`, `mat/*`, `phys/Particle.test.cc`).
6. Rebuild and run the whole unit test suite. Update reference values that
   changed because the data changed: temporarily add `PRINT_EXPECTED(x);`
   before the failing `EXPECT_*` and paste the printed values (see the
   `reference-result` skill). Remove the temporary lines.

## Constraints and gotchas

- Pre-commit rejects files over 100 KB; the generated file is about 60 KB.
  Raise `MUPP_NX`/`MUPP_NY` or the resampling factor in the script only if
  there is room; otherwise trim more.
- Units: tables are stored in CGS (`data.units = "cgs"`) and converted by
  `convert_to_native`.
- Only ASCII is allowed in code.
- Grids are resampled by 1/4 (minimum 12 points) except the energy loss
  (`dedx`) and msc tables. `dedx` is NOT thinned: `RangeGridCalculator` always
  integrates the range with cubic splines when there are 5 or more points, and
  on a coarse grid the spline oscillates to negative values ("negative value in
  range calculation"). See the `\todo` in `RangeGridCalculator.cc`.
- `WentzelVIMscParams` requires the same energy bounds for all particles, but
  Geant4 builds muon Wentzel VI tables over the full range while e-/e+ use
  Urban below 100 MeV. The script clips muon Wentzel VI tables to the e-/e+
  bounds (exact at a grid node). With `muon.msc` = `urban`, the Urban tables
  likewise do not match the e-/e+ bounds, and `urban_wentzelvi` is not
  supported for muons by `EmStandardPhysics`. This mismatch may be a
  limitation or bug in the main Celeritas code rather than the test data.
- Wentzel macroscopic cross sections always use the electron production cutoff;
  muons have no cutoff in `CutoffParams`.
- The file-based reader data (Seltzer-Berger, Livermore, ...) is not exported
  (`--no-reader-data`) because tests load it on demand. In the future this
  restriction may be relaxed by reading the Geant4 low-energy data during
  import and saving a trimmed version in the export.
- Tests using the data that read Geant4 data files must be registered with
  `${_needs_geant4}`, so the minimal (no Geant4/ROOT) build still passes.
