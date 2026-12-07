"""A split runs every job in this process, and every job sees the whole command line.

Precedence per job: model config < sequence registry < typed flags. CPU-only; `run_one`
is replaced by a recorder.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dapevo.datasets import paths as dp
from dapevo.datasets.spec import DatasetEvalSpec
from dapevo.evaluation import evaluate as mr


@pytest.fixture()
def fake_family(tmp_path, monkeypatch):
    """Family `demo` with two sequences, each with its own clip, rooted in tmp_path."""
    datasets = tmp_path / "configs" / "datasets"
    datasets.mkdir(parents=True)
    (datasets / "demo.yaml").write_text(
        "sequences:\n"
        "  seq_01: {start_index: 100, max_packets: 1000}\n"
        "  seq_02: {start_index: 7, max_packets: 0}\n"
    )
    (datasets / "roots.yaml").write_text(f"demo: {tmp_path / 'data'}\n")
    monkeypatch.setattr(dp, "_DATASETS_DIR", datasets)
    monkeypatch.setattr(dp, "_ROOTS_FILE", datasets / "roots.yaml")
    monkeypatch.delenv("DAPEVO_DEMO_ROOT", raising=False)


@pytest.fixture()
def model_configs(tmp_path):
    """Two model configs that set a flag the command line overrides and one it does not."""
    out = []
    for name, ppf in (("model_a", 64), ("model_b", 48)):
        p = tmp_path / f"{name}.yaml"
        p.write_text(
            f"arch: dapevo\ncheckpoint: ckpt.pth\nkeyframe_thresh: 12.5\npatches_per_frame: {ppf}\n"
        )
        out.append(str(p))
    return out


@pytest.fixture()
def recorded(monkeypatch):
    """Replace `run_one`; return the list it appends each job's parsed args to."""
    calls = []

    def fake_run_one(args, spec, *, write_summary=True):
        assert not write_summary, "a split writes one summary, not one per trial"
        calls.append(args)
        return {"ATE_cm": 1.0, "voxelization": "on-the-fly"}

    monkeypatch.setattr(mr, "run_one", fake_run_one)
    return calls


def _spec():
    def add_args(parser):
        parser.add_argument("--drop_invalid_rgb", action="store_true")

    return DatasetEvalSpec(name="Demo", label="Demo", add_args=add_args)


def test_every_typed_flag_reaches_every_job(fake_family, model_configs, recorded, tmp_path):
    mr.run_eval_main(
        _spec(),
        [
            "--model_config",
            model_configs[0],
            "--sequences",
            "demo:seq_01",
            "demo:seq_02",
            "--trials",
            "2",
            "--keyframe_thresh",
            "8",
            "--rgb_stride",
            "4",
            "--max_packets",
            "50",
            "--align_window_s",
            "5",
            "--no-plot",
            "--drop_invalid_rgb",
            "--output_root",
            str(tmp_path / "out"),
        ],
    )
    assert len(recorded) == 4
    for args in recorded:
        assert args.keyframe_thresh == 8.0  # typed flag beats the model config
        assert args.patches_per_frame == 64  # untyped: the model config's value
        assert args.rgb_stride == 4
        assert args.max_packets == 50  # typed flag beats the registry clip
        assert args.align_window_s == 5.0
        assert args.plot is False
        assert args.drop_invalid_rgb is True  # a dataset's own store_true flag
        assert str(args.output_dir).startswith(str(tmp_path / "out"))
    # Untyped: each sequence keeps its own registry clip.
    assert [a.start_index for a in recorded] == [100, 7, 100, 7]
    assert len({(str(a.output_dir), a.run_id) for a in recorded}) == 4


def test_jobs_run_model_major_then_trial_then_split_order(
    fake_family, model_configs, recorded, tmp_path
):
    mr.run_eval_main(
        _spec(),
        [
            "--model_configs",
            *model_configs,
            "--sequences",
            "demo:seq_02",
            "demo:seq_01",
            "--trials",
            "2",
            "--output_root",
            str(tmp_path / "out"),
        ],
    )
    order = [(a.model_config, Path(a.sequence).name) for a in recorded]
    a, b = model_configs
    assert order == [
        (a, "seq_02"),
        (a, "seq_01"),
        (a, "seq_02"),
        (a, "seq_01"),
        (b, "seq_02"),
        (b, "seq_01"),
        (b, "seq_02"),
        (b, "seq_01"),
    ]
    assert [x.patches_per_frame for x in recorded] == [64] * 4 + [48] * 4


def test_only_typed_keyframe_thresholds_are_marked_as_given(fake_family, model_configs):
    from dapevo.evaluation.cli import parse_eval_args

    typed = parse_eval_args(
        _spec(),
        ["--model_config", model_configs[0], "--sequence", "demo:seq_01", "--keyframe_thresh", "8"],
    )
    assert typed.keyframe_thresh == 8.0
    assert typed.keyframe_thresh_as_given == ("keyframe_thresh",)
    untyped = parse_eval_args(
        _spec(), ["--model_config", model_configs[0], "--sequence", "demo:seq_01"]
    )
    assert untyped.keyframe_thresh == 12.5  # the model config's, to be scaled
    assert untyped.keyframe_thresh_as_given == ()


def test_no_sequence_runs_every_sequence_of_the_dataset(
    fake_family, model_configs, recorded, tmp_path
):
    spec = _spec()
    spec.key = "demo"
    mr.run_eval_main(
        spec, ["--model_config", model_configs[0], "--output_root", str(tmp_path / "out")]
    )
    assert [Path(a.sequence).name for a in recorded] == ["seq_01", "seq_02"]


def test_no_sequence_without_a_sequence_list_raises(model_configs, recorded):
    spec = _spec()
    spec.key = "custom"
    with pytest.raises(ValueError, match="pass --sequence"):
        mr.run_eval_main(spec, ["--model_config", model_configs[0]])


def test_split_writes_one_results_csv_per_sequence(fake_family, model_configs, recorded, tmp_path):
    mr.run_eval_main(
        _spec(),
        [
            "--model_config",
            model_configs[0],
            "--sequences",
            "demo:seq_01",
            "demo:seq_02",
            "--trials",
            "2",
            "--output_root",
            str(tmp_path / "out"),
        ],
    )
    csvs = sorted((tmp_path / "out").rglob("results.csv"))
    assert [c.parent.name for c in csvs] == ["seq_01", "seq_02"]
    # One summary for the whole split, none per trial.
    summaries = list((tmp_path / "out").rglob("summary_*.txt"))
    assert [s.parent for s in summaries] == [tmp_path / "out" / "demo" / "summaries"]


def test_split_flags_are_stripped_and_the_rest_kept_in_order():
    argv = [
        "--split",
        "s.txt",
        "--keyframe_thresh",
        "8",
        "--sequences",
        "x:a",
        "x:b",
        "--model_configs",
        "a.yaml",
        "b.yaml",
        "--rgb_stride=2",
        "--trials",
        "3",
        "--no-continue_on_error",
        "--output_root",
        "/o",
        "--model_config",
        "m.yaml",
        "--sequence",
        "x:c",
        "--run_id",
        "r",
        "--no-plot",
        "--gate_override",
        "-1",
    ]
    assert mr._strip_split_flags(argv) == [
        "--keyframe_thresh",
        "8",
        "--rgb_stride=2",
        "--no-plot",
        "--gate_override",
        "-1",
    ]
