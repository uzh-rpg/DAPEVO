"""Where an evaluation run writes, and the tags that name its settings.

Every (dataset, model, sequence) owns one directory, shared by all its runs; the run
id in each filename tells the runs apart:

    outputs/<dataset>/[<vox_tag>/]<model>/<sequence>/
        trajectories/trajectory_<id>.txt     metrics/metrics_<id>.json
        plots/plot_<id>.pdf                  configs/dapevo_config_used_<id>.json
        results.csv                          stamped_groundtruth_us.txt
        timing/timing_<id>.json              (only with --debug)

`results.csv` and `stamped_groundtruth_us.txt` describe the sequence, not one run, so
they carry no id and are overwritten.

The summary table of an evaluation (all its models, sequences and trials) goes one
level up, beside the model directories:

    outputs/<dataset>/[<vox_tag>/]summaries/summary_<id>.txt
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Collection

from dapevo.config import DAPEVOConfig, arch_has_events

# Run outputs go to <repo>/outputs regardless of the cwd.
OUTPUTS_ROOT = Path(__file__).resolve().parents[2] / "outputs"

# Per-run artifact -> the subdirectory it lives in. The key is the logical
# filename; the stored name is that stem with `_<run_id>` before the suffix.
ARTIFACTS: dict[str, str] = {
    "trajectory.txt": "trajectories",
    "plot.pdf": "plots",
    "metrics.json": "metrics",
    "timing.json": "timing",
    "dapevo_config_used.json": "configs",
}

_ID_FORMAT = "%y%m%d_%H%M%S"


def new_run_id(seq_dir: "Path | None" = None, taken: "Collection[str]" = ()) -> str:
    """A sortable timestamp run id (`260724_143052`), unique within `seq_dir`.

    A `_NN` counter is appended when the id is already on disk or in `taken` (ids
    reserved but not yet written).
    """
    base = time.strftime(_ID_FORMAT)
    spoken_for = set(taken) | (existing_run_ids(seq_dir) if seq_dir is not None else set())
    if base not in spoken_for:
        return base
    for n in range(1, 1000):
        cand = f"{base}_{n:02d}"
        if cand not in spoken_for:
            return cand
    raise RuntimeError(f"Could not allocate a run id in {seq_dir} (1000 collisions on {base})")


def existing_run_ids(seq_dir: "Path | str") -> set[str]:
    """Every run id already present in a sequence directory."""
    seq_dir = Path(seq_dir)
    ids: set[str] = set()
    for name, sub in ARTIFACTS.items():
        stem, suffix = _split(name)
        d = seq_dir / sub
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if f.name.startswith(f"{stem}_") and f.name.endswith(suffix):
                ids.add(f.name[len(stem) + 1 : len(f.name) - len(suffix)])
    return ids


def new_summary_path(summaries_dir: "Path | str") -> Path:
    """`<summaries_dir>/summary_<id>.txt`, with an id unique in that directory."""
    summaries_dir = Path(summaries_dir)
    taken = {p.stem[len("summary_") :] for p in summaries_dir.glob("summary_*.txt")}
    return summaries_dir / f"summary_{new_run_id(taken=taken)}.txt"


def _split(name: str) -> tuple[str, str]:
    """`'trajectory.txt'` -> `('trajectory', '.txt')`."""
    p = Path(name)
    return p.stem, p.suffix


def ensure(path: Path) -> Path:
    """Create `path`'s parent directory and return `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class RunPaths:
    """The files one run writes into `seq_dir`, keyed by run id."""

    seq_dir: Path
    run_id: str

    @classmethod
    def create(
        cls, seq_dir: "Path | str", run_id: "str | None" = None, taken: "Collection[str]" = ()
    ) -> "RunPaths":
        """Build for `seq_dir`, allocating a fresh id when none is given (see `new_run_id`)."""
        seq_dir = Path(seq_dir).resolve()
        seq_dir.mkdir(parents=True, exist_ok=True)
        return cls(seq_dir, run_id or new_run_id(seq_dir, taken))

    def file(self, name: str) -> Path:
        """Path for a per-run artifact. Creates nothing; writers call `ensure`."""
        try:
            sub = ARTIFACTS[name]
        except KeyError:
            raise KeyError(
                f"Unknown run artifact {name!r}; add it to output_layout.ARTIFACTS."
            ) from None
        stem, suffix = _split(name)
        return self.seq_dir / sub / f"{stem}_{self.run_id}{suffix}"

    # Named accessors.
    @property
    def trajectory(self) -> Path:
        return self.file("trajectory.txt")

    @property
    def metrics(self) -> Path:
        return self.file("metrics.json")

    @property
    def timing(self) -> Path:
        return self.file("timing.json")

    @property
    def plot(self) -> Path:
        return self.file("plot.pdf")

    @property
    def config_json(self) -> Path:
        return self.file("dapevo_config_used.json")


def model_dir_name(model_config: "str | Path | None") -> str:
    """The model level of an output path, e.g. `dapevo`."""
    return Path(model_config).stem if model_config else "model"


def run_output_dir(
    dataset: str,
    model_config: "str | Path | None",
    sequence: str,
    *,
    vox_tag: str = "",
    root: "str | Path | None" = None,
) -> Path:
    """`<root>/<dataset>/[<vox_tag>/]<model>/<sequence>`; `root` defaults to `outputs/`."""
    # vox_tag keeps runs that differ only in online voxelization settings apart.
    parts = [p for p in (dataset, vox_tag, model_dir_name(model_config), sequence) if p]
    return Path(root or OUTPUTS_ROOT).joinpath(*parts)


def derive_output_dir(
    model_config: "str | None",
    sequence_ref: "str | None",
    vox_tag: str = "",
    root: "str | Path | None" = None,
) -> "Path | None":
    """Sequence output dir for a `<family>:<name>` reference, or None for a bare path.

    E.g. `uzh_fpv_davis:indoor_45_2 -> outputs/uzh_fpv_davis/dapevo/indoor_45_2`.
    """
    from dapevo.datasets.paths import parse_ref

    if not model_config or not sequence_ref:
        return None
    ref = parse_ref(str(sequence_ref))
    if ref is None:
        return None
    family, name = ref
    return run_output_dir(family, model_config, name, vox_tag=vox_tag, root=root)


def sequence_output_dir(
    dataset: str,
    model_config: "str | Path | None",
    sequence: "str | Path",
    *,
    vox_tag: str = "",
    root: "str | Path | None" = None,
) -> Path:
    """Output dir of one (model, sequence) under `root`.

    A `<family>:<name>` reference is filed under its family; a bare sequence path under
    `dataset`, by its directory name.
    """
    return derive_output_dir(model_config, str(sequence), vox_tag, root) or run_output_dir(
        dataset, model_config, Path(sequence).name, vox_tag=vox_tag, root=root
    )


def model_rel_from_config(model_config: "str | Path") -> str:
    """Display label for a model config: `<parent dir>/<stem>`.

    The parent is omitted when it is `model/` or `model_configs/`.
    """
    mc = Path(model_config)
    parent = mc.parent.name
    return mc.stem if parent in ("model", "model_configs") else f"{parent}/{mc.stem}"


def tartanevent_output_dir(model_config: Path, tag: str, root: "str | None") -> Path:
    """`<root>/tartan/<model>[_<packet settings>]`; `root` defaults to `outputs/`."""
    rel = model_rel_from_config(model_config.resolve())
    base = Path(root).resolve() if root else OUTPUTS_ROOT
    return base / "tartan" / (f"{rel}_{tag}" if tag else rel)


def _dt_tag(event_dt_ms: "float | None") -> str:
    """'med' for the median window, else e.g. '25ms' / '12.5ms'."""
    if event_dt_ms is None:
        return "med"
    val = float(event_dt_ms)
    return f"{int(val)}ms" if val.is_integer() else f"{val:g}ms"


def _packet_mode(args: argparse.Namespace) -> str:
    """'default', or e.g. 'x4', 'fill', 'x2fill'."""
    rate_mult = int(getattr(args, "event_rate_mult", None) or 1)
    fill = bool(getattr(args, "fill_missing_rgb", False))
    mode = (f"x{rate_mult}" if rate_mult > 1 else "") + ("fill" if fill else "")
    return mode or "default"


def _window_tag(args: argparse.Namespace) -> str:
    """'med' (median packet spacing), 'rgbmed' (camera frame interval), or e.g. '25ms'."""
    if getattr(args, "event_dt_ms", None) is not None:
        return _dt_tag(args.event_dt_ms)
    return "rgbmed" if getattr(args, "event_window", None) == "rgb" else "med"


def packet_plan_tag(args: argparse.Namespace, rgb_stride: int) -> str:
    """'' for the default packets, else e.g. 'rgb3_x3' or 'rgb3_rgbmed'."""
    parts = [f"rgb{int(rgb_stride)}"] if int(rgb_stride) != 1 else []
    if _packet_mode(args) != "default":
        parts.append(_packet_mode(args))
    if _window_tag(args) != "med":
        parts.append(_window_tag(args))
    return "_".join(parts)


def voxelization_tag(args: argparse.Namespace) -> str:
    """Output-path tag for non-default event settings, e.g. `events_x4_rgbmed`.

    Empty for the default packets and windows, and for `arch: dpvo`.
    """
    if not arch_has_events(getattr(args, "arch", None)):
        return ""
    mode, window = _packet_mode(args), _window_tag(args)
    return "" if (mode, window) == ("default", "med") else "_".join(["events", mode, window])


def voxelization_desc(args: argparse.Namespace) -> str:
    """Human-readable voxelization method for summaries, e.g. `on-the-fly x4/25ms`."""
    if not arch_has_events(getattr(args, "arch", None)):
        return "rgb-only (no voxelization)"
    if args.inputs.vox_dir:
        return "prevoxelized"
    return f"on-the-fly {_packet_mode(args)}/{_window_tag(args)}"


def voxelization_config(args: argparse.Namespace, cfg: DAPEVOConfig) -> dict:
    """The voxelization settings used for a run, for `dapevo_config_used.json`."""
    if not arch_has_events(cfg.arch):
        return {"rgb_only": True}
    if args.inputs.vox_dir:
        return {"prevoxelized": str(args.inputs.vox_dir)}
    return {
        "nbins": int(cfg.event_voxel_bins),
        "event_rate_mult": getattr(args, "event_rate_mult", None),  # None == 1
        "fill_missing_rgb": bool(getattr(args, "fill_missing_rgb", False)),
        "event_window": getattr(args, "event_window", None) or "packets",
        "event_dt_ms": getattr(args, "event_dt_ms", None),  # None == from event_window
        "raw_time_unit": args.inputs.time_unit,
    }


def resolve_output_dir(args: argparse.Namespace, dataset: str) -> tuple[Path, RunPaths]:
    """Validate `args.sequence`, then resolve the output directory and this run's id.

    Returns `(sequence, paths)` and creates the output directory. `args.output_dir` is
    used when set (split jobs), else derived under `--output_root`.
    """
    if args.sequence is None:
        raise ValueError("Missing --sequence.")
    sequence = Path(args.sequence).resolve()
    if not sequence.is_dir():
        raise FileNotFoundError(f"Sequence directory not found: {sequence}")

    if getattr(args, "output_dir", None) is None:
        root = Path(args.output_root).resolve() if getattr(args, "output_root", None) else None
        args.output_dir = sequence_output_dir(
            dataset,
            getattr(args, "model_config", None),
            getattr(args, "sequence_ref", None) or sequence,
            vox_tag=voxelization_tag(args),
            root=root,
        )
    paths = RunPaths.create(args.output_dir, getattr(args, "run_id", None))
    args.run_id = paths.run_id
    print(f"[output] {paths.seq_dir}  (run {paths.run_id})")
    return sequence, paths
