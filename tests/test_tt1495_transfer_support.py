"""Check the historical speed comparison without running a court."""
from pathlib import Path

import pytest

from scripts.experimental import tt1495_transfer_support as study
from scripts.experimental.tt4_transfer_trial import _read


def test_reconstruct_observed_drop_without_referee():
    row = _read(study.ROOT / "summary.json")["drops"][-1]
    z = _read(Path(row["source"]))
    v, c = study.reconstruct(z["history"], z["before"], z["after"])
    assert study.summarize(v) == pytest.approx(row["vertical"])
    assert study.summarize(c) == pytest.approx(row["crossing"])
    assert len(v) == len(c) == 62


def test_checkpoint_and_speed_support(tmp_path, monkeypatch):
    expected = _read(study.ROOT / "summary.json")
    # TT1495 locates TT1295 next to its output directory.
    (tmp_path / "tt1295_coupled_shift").symlink_to(
        (study.ROOT.parent / "tt1295_coupled_shift").resolve(), target_is_directory=True)
    monkeypatch.setattr(study, "ROOT", tmp_path / "audit")
    study.run()
    got = _read(study.ROOT / "summary.json")
    assert got == expected
    assert sum(got["table_returns"]) == 56 and got["only_changed_field"] == "table"
    assert got["crossings_below_table_min"] == got["crossing_mps"]["n"] == 485
    assert got["vertical_mps"]["n"] == 489
    assert got["crossing_mps"]["maximum"] < got["table_mps"]["minimum"]
