# Geometry interface (geocel)

Read `@doc/implementation/geometry.rst` before changing anything here. It
defines the terminology that the code relies on.

## Volume terminology

- **Volume** (`VolumeId`): user-defined logical volume ("canonical" volume); a
  *node* in the volume graph.
- **Implementation volume** (`ImplVolumeId`): a geometry-package-specific
  detail (ORANGE universe/cell, VecGeom logical volume, ...). Do not expose it
  outside the track views and geometry params.
- **Volume instance** (`VolumeInstanceId`): one placement of a volume inside
  an enclosing volume (Geant4 physical volume, VecGeom placed volume). It is an
  *edge* in the graph. The world volume's own instance (`world_instance()`) may
  be null.
- **Unique instance** (`VolumeUniqueInstanceId`): the full path of instances
  from the world to a node (a Geant4 "touchable"), encoded as a single 64-bit
  integer from precomputed descendant counts. The world is
  `world_unique_instance` (0). The world's own instance is *not* part of the
  path. Null means "outside".
- **Level** (`VolumeLevelId`): depth in the path; `num_volume_levels` is the
  maximum depth of the graph, and a path has at most one fewer entry.

## Unique instances

- The number of unique instances can be huge. **Never** use a
  `VolumeUniqueInstanceId` as a key of a map/array or size anything by
  `num_unique_instances`. Store/key on the most-local `VolumeInstanceId` (the
  last element of the path) or on `VolumeId`, and reconstruct on the host.
- **Device (build)**: `VolumePathAccumulator` (from
  `AllVolumesView::path_accumulator()`) folds one `VolumeInstanceId` at a
  time, with no path buffer. Feed it from
  `GeoTrackView::foreach_volume_path`; seeding with a null ID and including
  the world instance gives the same result as seeding with
  `world_unique_instance` and skipping it. Do not store per-level arrays of
  instances (sizing them by `num_volume_levels` per track) in state data; store
  one unique ID.
- **Host (decode)**: `VolumePathFinder` inverts the accumulator. It needs a
  scratch buffer with at least `num_volume_levels - 1` entries, returns a span
  into it, and returns an empty span for the world (`uid == 0`). For a Geant4-style
  history (the world instance is always defined for Geant4) pre-fill
  `world_instance()` as the front entry of the buffer and pass
  `buffer.subspan(1)` to the finder, as `UniqueVolumeToString` and
  `LevelTouchableUpdater` do. `UniqueVolumeToString` requires a world
  instance; manually built non-Geant4 graphs may lack one.
- Examples: optical `DetectorExecutor`, `StepGatherExecutor` (build);
  `LevelTouchableUpdater` and `LarStandaloneRunner::hit` (decode).

## Interfaces

- `GeoParamsInterface`/`GeoTrackInterface` define what every geometry package
  (`orange/`, `vg/`, `g4/`) provides. A new track-view method must be added to
  all of them, to the `CheckedGeoTrackView`/`WrappedGeoTrackView` forwarding
  wrappers, and to the shared geometry test suite.
- `VolumeParams` owns the volume graph (host); `VolumeParamsData`, accessed
  on device through `AllVolumesView`, holds the same data.
- `geocel` may not depend on `orange` or `celeritas`; Geant4/VecGeom/ROOT code
  lives in the `g4/`, `vg/` subdirectories (guarded by `CELERITAS_USE_<Pkg>`).
