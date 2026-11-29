"""Compare post-rally retention with fast learning alone on the same 23 actual games."""

from . import tt110_retain_repairs as trial
from .tt4_transfer_trial import _read, _write
from .tt66_memory_report import compare
from .tt80_course_report import matched_subset


def run():
    paths = {name: trial.ROOT / (name + ".json.gz") for name in ("episodic", "repair")}
    report = compare(paths, 23)
    groups = {name: _read(path)["rows"] for name, path in paths.items()}
    ordinary = _read(trial.origin.ROOT / "live.json.gz")
    if ordinary["cards"][1:24] != _read(trial.PLAN)["practice"]:
        raise ValueError("Original assignments differ")
    report["ordinary_totals"] = sum(
        r["score"]["learner"] for r in ordinary["rows"][1:24]
    )
    report["matched"] = matched_subset(groups["episodic"], groups["repair"])
    report["retained_fragments"] = sum(
        r["retention"]["stored"] for r in groups["repair"]
    )
    _write(trial.ROOT / "comparison.json", report)


if __name__ == "__main__":
    run()
