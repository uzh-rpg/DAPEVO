"""What a dataset module declares: a `DatasetEvalSpec` and/or a `PreprocessSpec`.

They hold the dataset-specific parts of evaluation (`dapevo.evaluation.evaluate`) and
of preprocessing (`dapevo.preprocess.stages`). Stdlib only, to avoid import cycles.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

# Register dataset-specific argparse flags.
AddArgs = Callable[[argparse.ArgumentParser], None]

# Resolve one sequence: set loader paths / intrinsics on `args` and fill `args.inputs`.
Prepare = Callable[[argparse.Namespace], None]

# Resolve the ground-truth file for a sequence (or None when unavailable).
ResolveGT = Callable[[argparse.Namespace, Path], Optional[Path]]

# Map one split-file entry to the worker CLI flags that select that sequence.
EntryToArgv = Callable[[Path], List[str]]

# Build the raw-event reader (an `EventSource`, typed loosely to avoid the import).
EventSourceFactory = Callable[[argparse.Namespace], "object"]

# A stage takes (spec, args, sequence_dir, out_dir) and does one step of the work.
Stage = Callable[["PreprocessSpec", argparse.Namespace, Path, Path], None]

# Build the raw-event reader for one sequence, at preprocessing time.
PreprocessEventSourceFactory = Callable[["PreprocessSpec", argparse.Namespace, Path], object]

# Find every sequence under a root (when preprocessing is given no `--sequence`).
Discover = Callable[[Path], Sequence[Path]]

# The uncompressed copy of a compressed `events.h5` that online voxelization reads.
UNCOMPRESSED_EVENTS = "events_uncompressed.h5"


@dataclass
class SequenceInputs:
    """What a dataset's `prepare` resolved for one sequence, kept on `args.inputs`."""

    needs_events: bool = True  # False under the RGB-only arch
    time_unit: str = "us"  # unit of the raw frame and event timestamps
    raw_events: Optional[str] = None  # event file, voxelized online
    rectify_map: Optional[str] = None  # rectification map for the raw events
    vox_dir: Optional[str] = None  # stored (prevoxelized) voxels, if any
    vox_timestamps: Optional[str] = None  # their timestamps file
    frame_hw: Optional[Tuple[int, int]] = None  # frame size, for event files without one
    rgb_remap: Any = None  # undistortion maps for the frames
    event_lut: Any = None  # undistortion lookup for the events
    invalid_rgb_names: FrozenSet[str] = frozenset()  # frames whose RGB is unusable
    # Copied from the dataset's spec.
    event_source_factory: Optional[EventSourceFactory] = None
    training_window_ms: Optional[float] = None
    # Counted by the packet builder.
    n_rgb_dropped_invalid: int = 0


def _default_entry_to_argv(entry: Path) -> List[str]:
    """Default: a split entry is a `<family>:<name>` registry reference."""
    return ["--sequence", str(entry)]


@dataclass
class DatasetEvalSpec:
    """The dataset-specific parts of a single-sequence evaluation."""

    name: str  # display name, e.g. "UZH-FPV_davis"
    label: str  # plot/report title, e.g. "UZH-FPV DAPEVO"
    # Registry key, set by `load_eval_spec`; names configs/datasets/<key>.yaml and outputs/<key>/.
    key: str = ""

    # Ground-truth resolver for the default DEVO `ate_real` flow.
    resolve_gt: Optional[ResolveGT] = None
    # Optional path/intrinsics wiring run before the sequence is evaluated.
    prepare: Optional[Prepare] = None
    # Build the raw-event reader.
    event_source_factory: Optional[EventSourceFactory] = None
    # Optional extra CLI flags.
    add_args: Optional[AddArgs] = None
    # How a split entry becomes the job's sequence-selecting CLI flags.
    entry_to_argv: EntryToArgv = field(default=_default_entry_to_argv)
    # GT/estimate association tolerance (s) when --sync_max_diff is not given.
    sync_max_diff: float = 0.01
    # Event-window width (ms) of the data the model was trained on, when this dataset
    # is that data; a run with other windows warns.
    training_window_ms: Optional[float] = None


@dataclass
class PreprocessSpec:
    """The dataset-specific half of preprocessing."""

    key: str  # registry key; also configs/datasets/<key>.yaml
    label: str  # human name for progress output

    # --- stages, in order; `scripts/preprocess.py --stage` runs just one ---
    stages: Tuple[str, ...] = ("voxelize",)
    # Stages the dataset implements itself, tried before `stages.STAGES`.
    stage_impls: Dict[str, Stage] = field(default_factory=dict)
    # Stages run only when named with `--stage`, each with its own done marker.
    optional_stages: Dict[str, str] = field(default_factory=dict)

    # --- frames and their timestamps, relative to the sequence ---
    image_dir: str = "image_left"
    image_glob: str = "*.png"
    timestamps: str = "timestamps.txt"
    # Unit of that timestamps file. Voxel windows are always computed in µs.
    ts_unit: str = "us"

    # --- events ---
    event_source: Optional[PreprocessEventSourceFactory] = None

    # --- output layout ---
    # Subdirectory of the output the voxels go in.
    vox_dir: str = "voxels"
    # Source frames are symlinked into this subdirectory of the output; None skips that.
    rgb_link_dir: Optional[str] = "rgb"

    # --- CLI / batch ---
    add_args: Optional[Callable[[argparse.ArgumentParser], None]] = None
    discover: Optional[Discover] = None
    # Glob (relative to a sequence) that exists once the sequence is done.
    done_marker: str = "voxels/*.h5"
    # Output directory name of one discovered sequence, under `--out_root`.
    out_name: Callable[[Path], str] = lambda seq: seq.name
    # Output directory of one sequence without `--out_root`: by default the sequence itself.
    default_out_dir: Callable[[Path], Path] = lambda seq: seq
