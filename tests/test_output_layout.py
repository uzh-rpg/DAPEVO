"""The eval output layout (CPU-only): one directory per (dataset, model, sequence), with
runs told apart by a run id in each filename, and run ids that never collide.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from dapevo.evaluation.output_layout import (
    ARTIFACTS,
    OUTPUTS_ROOT,
    RunPaths,
    derive_output_dir,
    ensure,
    existing_run_ids,
    new_summary_path,
    resolve_output_dir,
    run_output_dir,
)

# --- layout builders ---


def _rel(p: Path) -> str:
    return str(p.relative_to(OUTPUTS_ROOT))


def test_derive_output_dir_is_model_major():
    """<dataset>/<model>/<sequence>; the dataset folder is the name --dataset takes."""
    got = derive_output_dir(
        "configs/model/dapevo.yaml",
        "uzh_fpv_davis:indoor_45_2",
    )
    assert _rel(got) == "uzh_fpv_davis/dapevo/indoor_45_2"


def test_derive_output_dir_needs_a_registry_reference():
    """A bare path has no dataset or sequence name, so no output dir is derived."""
    assert derive_output_dir("configs/model/dapevo.yaml", "/data/some/seq") is None
    assert derive_output_dir("configs/model/dapevo.yaml", None) is None


def test_voxelization_tag_is_a_path_level():
    """An on-the-fly voxelization is its own level, so a rate sweep cannot collide."""
    got = run_output_dir(
        "HKU", "configs/model/dapevo.yaml", "hku_tran_rota", vox_tag="events_up4x_med"
    )
    assert _rel(got) == "HKU/events_up4x_med/dapevo/hku_tran_rota"


def test_prevoxelized_runs_have_no_extra_level():
    got = run_output_dir("HKU", "configs/model/dapevo.yaml", "hku_tran_rota")
    assert _rel(got) == "HKU/dapevo/hku_tran_rota"


def test_a_single_run_writes_under_output_root(tmp_path):
    """--output_root holds for one run as for a split, bare sequence paths included."""
    seq = tmp_path / "seq_07"
    seq.mkdir()
    args = argparse.Namespace(
        sequence=str(seq),
        sequence_ref=None,
        arch="dpvo",
        model_config="configs/model/dpvo.yaml",
        output_root=str(tmp_path / "out"),
        run_id=None,
    )
    _, paths = resolve_output_dir(args, "Demo")
    assert paths.seq_dir == tmp_path / "out" / "Demo" / "dpvo" / "seq_07"


# --- RunPaths ---


def test_every_artifact_round_trips(tmp_path):
    """Each known artifact gets its own subdir and carries the run id."""
    paths = RunPaths.create(tmp_path / "seq", run_id="260724_143052")
    for name, subdir in ARTIFACTS.items():
        p = paths.file(name)
        assert p.parent == paths.seq_dir / subdir
        assert p.name == f"{Path(name).stem}_260724_143052{Path(name).suffix}"


def test_asking_for_a_path_creates_nothing(tmp_path):
    """`file()` is pure: asking for an artifact's path creates no directory."""
    paths = RunPaths.create(tmp_path / "seq", run_id="abc")
    for name in ARTIFACTS:
        assert not paths.file(name).parent.exists(), name
    assert paths.timing.is_file() is False
    assert not paths.timing.parent.exists()

    # `ensure` is what a writer calls, and it is what creates the directory.
    assert ensure(paths.metrics) == paths.metrics
    assert paths.metrics.parent.is_dir()


def test_named_accessors_match_the_table(tmp_path):
    paths = RunPaths.create(tmp_path / "seq", run_id="abc")
    assert paths.trajectory == paths.file("trajectory.txt")
    assert paths.metrics == paths.file("metrics.json")
    assert paths.timing == paths.file("timing.json")
    assert paths.plot == paths.file("plot.pdf")
    assert paths.config_json == paths.file("dapevo_config_used.json")


def test_unknown_artifact_is_rejected(tmp_path):
    paths = RunPaths.create(tmp_path / "seq", run_id="abc")
    with pytest.raises(KeyError, match="output_layout.ARTIFACTS"):
        paths.file("something_new.json")


def test_run_ids_never_collide(tmp_path):
    """Two runs started in the same second get distinct ids."""
    seq = tmp_path / "seq"
    first = RunPaths.create(seq)
    ensure(first.trajectory).write_text("x")
    second = RunPaths.create(seq)
    ensure(second.trajectory).write_text("y")
    assert first.run_id != second.run_id
    assert existing_run_ids(seq) == {first.run_id, second.run_id}
    assert first.trajectory.read_text() == "x"


def test_summary_paths_never_collide(tmp_path):
    """Two summaries written in the same second get distinct names."""
    first = ensure(new_summary_path(tmp_path / "summaries"))
    first.write_text("x")
    second = new_summary_path(tmp_path / "summaries")
    assert first != second
    assert first.parent == second.parent == tmp_path / "summaries"
    assert second.name.startswith("summary_") and second.suffix == ".txt"


def test_ids_reserved_before_any_file_exists_do_not_collide(tmp_path, monkeypatch):
    """Ids reserved through `taken` stay distinct before any file exists."""
    import dapevo.evaluation.output_layout as rp

    monkeypatch.setattr(rp.time, "strftime", lambda *_: "260724_143052")
    seq = tmp_path / "seq"
    reserved: list[str] = []
    for _ in range(3):
        reserved.append(RunPaths.create(seq, taken=reserved).run_id)
    assert len(set(reserved)) == 3
    assert reserved == ["260724_143052", "260724_143052_01", "260724_143052_02"]
