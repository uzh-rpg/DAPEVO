"""Command-line flags shared by the entry points, and turning them into a config.

`parse_eval_args` builds the `scripts/evaluate.py` parser, seeded with the model config
and the sequence's registry entry; `build_dapevo_cfg` turns parsed flags into a
`DAPEVOConfig`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from dapevo.config import DAPEVOConfig, load_run_config
from dapevo.datasets.spec import SequenceInputs
from dapevo.stream.packet_plan import EVENT_WINDOW_CHOICES

# A run is a model config plus --sequence <family>:<name>. Precedence, low to high:
# model config < sequence registry < CLI flags.
CONFIG_PATH_FLAGS = ("model_config",)
DEFAULT_MODEL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "model" / "dapevo.yaml"

# Read early: the sequence's registry entry supplies start_index/max_packets defaults.
SEQUENCE_SELECTOR_FLAGS = ("sequence",)

# Accepted only on the command line; dropped from config files.
CLI_ONLY_KEYS = ("output_root", "run_id")


def resolve_run_configs(argv=None):
    """Load and merge the config files named by the config-path flags in `argv`.

    Returns `(remaining_argv, merged_cfg_dict, paths)`; `paths` maps each flag in
    `CONFIG_PATH_FLAGS` to its path.
    """
    from dapevo.datasets.paths import resolve as resolve_dataset_paths

    rest, paths = split_argv_config_paths(argv, CONFIG_PATH_FLAGS)
    paths["model_config"] = paths["model_config"] or str(DEFAULT_MODEL_CONFIG)
    merged: Dict[str, Any] = {}
    for flag in CONFIG_PATH_FLAGS:  # low -> high precedence
        merged.update(load_run_config(paths[flag]))

    rest, selectors = split_argv_config_paths(rest, SEQUENCE_SELECTOR_FLAGS)
    if selectors.get("sequence"):
        merged["sequence"] = selectors["sequence"]

    # Expand `family:name` into paths and clip bounds; a bare directory is kept as is.
    merged = resolve_dataset_paths(merged)
    for key in CLI_ONLY_KEYS:
        merged.pop(key, None)
    return rest, merged, paths


def split_argv_config_paths(
    argv: list[str] | None, names: tuple[str, ...]
) -> tuple[list[str], Dict[str, str | None]]:
    """Parse only the given `--<name>` flags; returns `(remaining_argv, {name: value_or_None})`."""
    # allow_abbrev=False so --sequence is not consumed here as a prefix of a longer
    # flag such as --sequences.
    mini = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for n in names:
        mini.add_argument(f"--{n}", type=str, default=None)
    known, rest = mini.parse_known_args(argv)
    return rest, {n: getattr(known, n) for n in names}


def _coerce_action_value(action: argparse.Action, value: Any) -> Any:
    # nargs: accept a list/tuple and coerce each item.
    if action.nargs not in (None, 0, "?") and value is not None:
        if not isinstance(value, (list, tuple)):
            raise TypeError(
                f"Expected list for '{action.dest}' (nargs={action.nargs}), got {type(value)}"
            )
        if action.type is None:
            return list(value)
        return [action.type(v) for v in value]

    if action.type is not None and value is not None:
        return action.type(value)
    return value


def apply_run_config_as_defaults(parser: argparse.ArgumentParser, run_cfg: Dict[str, Any]) -> None:
    """Apply a run config dict as parser defaults (type-coerced when possible)."""
    defaults: Dict[str, Any] = {}
    for action in parser._actions:
        dest = getattr(action, "dest", None)
        if dest and dest != "help" and dest in run_cfg:
            defaults[dest] = _coerce_action_value(action, run_cfg[dest])
    if defaults:
        parser.set_defaults(**defaults)


def add_config_path_args(parser: argparse.ArgumentParser, paths: Dict[str, Any]) -> None:
    """Register --model_config, defaulting to the path found by `resolve_run_configs`."""
    parser.add_argument(
        "--model_config",
        type=str,
        default=paths.get("model_config"),
        help="Model config (default: configs/model/dapevo.yaml; "
        "configs/model/dpvo.yaml runs the DPVO baseline).",
    )


# CLI flags copied onto DAPEVOConfig when not None.
_OVERRIDE_FIELDS = (
    "arch",
    "checkpoint",
    "patches_per_frame",
    "patch_selector",
    "drop_modality",
    "gate_override",
    "rgb_stride",
    "rgb_phase",
    "event_patch_selector",
    "event_voxel_bins",
    "keyframe_culling",
    "keyframe_thresh",
    "keyframe_index",
    "keyframe_thresh_evt_only",
    "init_requires_joint",
    "optimization_window",
    "patch_lifetime",
    "removal_window",
    "skip_empty_event_voxels",
    "min_event_frac",
    "update_compile",
    "patchify_compile",
    "profile_timing",
)


def add_packet_plan_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register the flags that decide when packets happen.

    `--rgb_stride` and `--rgb_phase` are model-config keys, registered by
    `add_model_cli_args`.
    """
    parser.add_argument(
        "--event_rate_mult",
        type=int,
        default=None,
        help="Packets per interval between the RGB frames that --rgb_stride keeps; "
        "all but the first carry events only. With --rgb_stride K, K keeps the "
        "events at the camera's frame rate.",
    )
    parser.add_argument(
        "--fill_missing_rgb",
        action="store_true",
        help="Put the packets on a uniform grid at the camera's median frame "
        "interval, so a frame the camera dropped becomes an event-only packet. "
        "Needs evenly spaced frames and --rgb_stride 1.",
    )
    parser.add_argument(
        "--event_window",
        type=str,
        choices=list(EVENT_WINDOW_CHOICES),
        default=None,
        help="Event-window width: 'packets' (default) is the median packet spacing; "
        "'rgb' is the camera's median frame interval, whatever --rgb_stride is.",
    )
    parser.add_argument(
        "--event_dt_ms",
        type=float,
        default=None,
        help="Fixed event-window width in ms (e.g. 25); overrides --event_window.",
    )


def add_packet_source_cli_args(
    parser: argparse.ArgumentParser, *, max_packets_default: int = 0
) -> None:
    """Register the sequence, output, loader, packet-plan and model flags."""
    # Sequence / output.
    parser.add_argument(
        "--sequence",
        type=Path,
        default=None,
        help="Sequence to run: <family>:<name> (e.g. uzh_fpv_davis:indoor_forward_7), "
        "as listed in configs/datasets/<family>.yaml, or a directory path. "
        "Default: every sequence of the dataset.",
    )
    parser.add_argument("--sequence_ref", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root of the output tree (default: the repo's outputs/). "
        "Each run writes to "
        "<root>/<dataset>/[<vox_tag>/]<model>/<sequence>/.",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Id in the names of the files this run writes (plots/plot_<id>.pdf, ...). "
        "Default: a timestamp.",
    )

    # Packet source / loader.
    parser.add_argument(
        "--intrinsics",
        type=float,
        nargs=4,
        default=[320.0, 320.0, 320.0, 240.0],
        help="fx fy cx cy used by the loader.",
    )
    parser.add_argument(
        "--intrinsics_file",
        type=str,
        default=None,
        help="Optional path to a 4-float intrinsics text file (fx fy cx cy).",
    )
    parser.add_argument("--rgb_ext", type=str, default=".png", help="Image extension.")
    parser.add_argument(
        "--rgb_dir",
        type=str,
        default=None,
        help="Override RGB image directory (default: <sequence>/images_undistorted).",
    )
    parser.add_argument("--timestamps", type=str, default=None, help="Frame timestamps file (µs).")
    parser.add_argument("--start_index", type=int, default=0, help="First camera frame to use.")
    parser.add_argument(
        "--max_packets",
        type=int,
        default=max_packets_default,
        help="Camera frames to use from --start_index; 0 = all of them.",
    )
    parser.add_argument(
        "--stream_packets",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load packets lazily in a background thread instead of preloading "
        "the whole sequence onto the GPU.",
    )

    add_packet_plan_cli_args(parser)
    add_model_cli_args(parser)


def add_model_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register one flag per model-config key.

    Defaults are None, so the model config's value is used unless the flag is given.
    """
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Trained DAPEVO checkpoint (usually via --model_config).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["dapevo", "dpvo"],
        default=None,
        help="Architecture: 'dapevo' (RGB + events, the default) or 'dpvo' "
        "(the RGB-only DPVO baseline).",
    )
    parser.add_argument(
        "--patches_per_frame",
        type=int,
        default=None,
        help="Patches per keyframe (each carries both descriptors).",
    )
    parser.add_argument(
        "--patch_selector",
        type=str,
        choices=["random", "event_scorer"],
        default=None,
        help="Where the patch centroids come from: 'random' (what "
        "training used) or 'event_scorer' (where events fired).",
    )
    parser.add_argument(
        "--drop_modality",
        type=str,
        choices=["rgb", "evt"],
        default=None,
        help="Zero one modality of the fused model: 'evt' leaves RGB only, "
        "'rgb' leaves events only.",
    )
    parser.add_argument(
        "--rgb_stride",
        type=int,
        default=None,
        help="Keep every K-th camera frame (1 = all). Add --event_rate_mult K to "
        "keep the events at the camera's frame rate.",
    )
    parser.add_argument(
        "--rgb_phase",
        type=int,
        default=None,
        help="Which frames --rgb_stride keeps: those with (index + phase) %% stride == 0.",
    )
    parser.add_argument(
        "--event_patch_selector",
        type=str,
        choices=["random", "scorer"],
        default=None,
        help="Selector the event patchifier is built with; "
        "--patch_selector event_scorer needs 'scorer'.",
    )
    parser.add_argument(
        "--event_voxel_bins",
        type=int,
        default=None,
        help="Temporal bins of the event voxel grid (the checkpoints use 5).",
    )
    parser.add_argument(
        "--optimization_window",
        type=int,
        default=None,
        help="Number of most recent frames that bundle adjustment optimizes.",
    )
    parser.add_argument(
        "--patch_lifetime",
        type=int,
        default=None,
        help="A patch gets edges only to frames fewer than this many frames away.",
    )
    parser.add_argument(
        "--removal_window",
        type=int,
        default=None,
        help="Edges of patches older than this many frames are removed.",
    )
    parser.add_argument(
        "--keyframe_thresh",
        type=float,
        default=None,
        help="Keyframe culling threshold in feature-map px (image px / 4), used as "
        "given. Default: the model config's value, scaled from 640 px to the "
        "input width.",
    )
    parser.add_argument(
        "--keyframe_index",
        type=int,
        default=None,
        help="How many frames behind the newest one the culling candidate is "
        "(default 4, as in DPVO). Must be below optimization_window.",
    )
    parser.add_argument(
        "--keyframe_thresh_evt_only",
        type=float,
        default=None,
        help="Culling threshold for candidates without RGB; same units and scaling "
        "as --keyframe_thresh.",
    )
    parser.add_argument(
        "--init_requires_joint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Initialize only from packets that have RGB (default on). Event-only "
        "packets before that are left out of the trajectory.",
    )
    parser.add_argument(
        "--skip_empty_event_voxels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Do not track event-only packets whose voxel is empty; they repeat "
        "the previous pose (default on).",
    )
    parser.add_argument(
        "--min_event_frac",
        type=float,
        default=None,
        help="Fraction of non-zero cells below which a voxel counts as empty for "
        "--skip_empty_event_voxels (default 0: only an all-zero voxel).",
    )
    parser.add_argument(
        "--keyframe_culling",
        type=str,
        choices=["subgraph", "original"],
        default=None,
        help="Frames a culling candidate is compared with: 'subgraph' (default), "
        "the nearest frames of its own modality; 'original', its immediate "
        "neighbors, as in DPVO.",
    )
    parser.add_argument(
        "--update_compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile the update operator (default on; about 10 s of warmup per process).",
    )
    parser.add_argument(
        "--patchify_compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile the patchify path with CUDA graphs "
        "(default on). Same one-time warmup as --update_compile.",
    )
    parser.add_argument(
        "--gate_override",
        type=float,
        default=None,
        help="Ablation: fix CorrGate to this constant on every edge "
        "(0 = RGB only, 1 = events only).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Verbose logging plus a per-stage timing JSON. Off by default.",
    )
    parser.add_argument(
        "--profile_timing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Measure per-component CUDA time and print the ms/frame table (default on).",
    )


def add_eval_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register the ground-truth, metrics and plotting flags."""
    parser.add_argument("--groundtruth", type=Path, default=None, help="Override GT TUM text file.")
    parser.add_argument(
        "--no_gt",
        action="store_true",
        help="Do not load ground truth: skip APE/ATE, association, and GT overlay "
        "plots; --plot uses the estimate only.",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save trajectory plots.",
    )
    parser.add_argument(
        "--plot_plane",
        choices=["xy", "xz", "yz"],
        default="xy",
        help="2D projection for DPVO plot_trajectory.",
    )
    parser.add_argument(
        "--sync_max_diff",
        type=float,
        default=None,
        help="Max timestamp difference in seconds when matching estimated poses to "
        "GT. Default: the dataset's own.",
    )
    parser.add_argument(
        "--align_window_s",
        type=float,
        default=None,
        help="Fit the Sim(3) alignment on the first N seconds only and measure the "
        "error over the whole trajectory. Default: fit on the whole trajectory.",
    )


def add_multi_eval_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register the split and multi-trial flags.

    `--split`, `--sequences`, several `--model_configs` or `--trials` > 1 select
    the split driver, which runs every job in this process.
    """
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split file: one '<family>:<name>' reference per line "
        "('#' comments and blank lines allowed).",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        metavar="FAMILY:NAME",
        help="Sequences to evaluate, as <family>:<name>; alternative to --split.",
    )
    parser.add_argument(
        "--model_configs",
        nargs="+",
        default=None,
        metavar="YAML",
        help="Model configs to evaluate (defaults to the single --model_config).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Repeated runs per (model, sequence); mean, median and std are reported.",
    )
    parser.add_argument(
        "--continue_on_error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip failed runs instead of aborting.",
    )


def build_dapevo_cfg(args: argparse.Namespace, base: "DAPEVOConfig | None" = None) -> DAPEVOConfig:
    """Build a `DAPEVOConfig` from the parsed flags, on top of `base` if given.

    Flags that are unset or not defined by the script are skipped.
    """
    cfg = base if base is not None else DAPEVOConfig()
    for name in _OVERRIDE_FIELDS:
        v = getattr(args, name, None)
        if v is not None:
            setattr(cfg, name, v)
    if getattr(args, "debug", False):
        cfg.debug = True
    return cfg


def typed_keyframe_thresholds(args: argparse.Namespace) -> "tuple[str, ...]":
    """Names of the keyframe thresholds set on `args`.

    On args parsed without model-config defaults, these are the ones typed on the
    command line, which are used unscaled.
    """
    return tuple(
        k
        for k in ("keyframe_thresh", "keyframe_thresh_evt_only")
        if getattr(args, k, None) is not None
    )


def build_eval_parser(spec, cfg_paths):
    """Assemble the shared eval argparse parser for `spec` (single + multi flags)."""
    parser = argparse.ArgumentParser(description=f"DAPEVO evaluation on {spec.name}.")
    add_config_path_args(parser, cfg_paths)
    add_packet_source_cli_args(parser)
    add_eval_cli_args(parser)
    add_multi_eval_cli_args(parser)
    if spec.add_args is not None:
        spec.add_args(parser)
    return parser


def parse_eval_args(spec, argv: "list[str] | None" = None):
    """Parse the shared eval CLI for `spec`."""
    argv_rest, run_cfg, cfg_paths = resolve_run_configs(argv)
    parser = build_eval_parser(spec, cfg_paths)
    apply_run_config_as_defaults(parser, run_cfg)
    args = parser.parse_args(argv_rest)
    # Thresholds typed on the command line are used as given; the model config's are
    # scaled to the input width. A parser without the config defaults tells them apart.
    args.keyframe_thresh_as_given = typed_keyframe_thresholds(
        build_eval_parser(spec, cfg_paths).parse_args(argv_rest)
    )
    # GT association tolerance (s): the dataset's default, set by its GT rate.
    if args.sync_max_diff is None:
        args.sync_max_diff = spec.sync_max_diff
    # Replaced per sequence by `evaluate.run_one`.
    args.inputs = SequenceInputs()
    return args
