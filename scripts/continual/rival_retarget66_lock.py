"""Pin a development-selected update before the separate transfer archive."""
import json
from pathlib import Path
from . import rival_retarget66_live as live, rival_retarget66_report as report
from .rival_retarget66_read import ROOT, pins
from .rival_clock38_history import checked, save

LOCK = ROOT/"lock.json"
PLAN = ROOT/"TRANSFER.md"
ROLES = ("fixed","cold","raw","reset","wrong")


def decision():
    files = live.sources() | {PLAN, Path(__file__)}
    record = checked(report.SUMMARY, files)
    results = record["early"]["total"]["roles"]["cold"]
    assert results["total"] == [185,178,171] and results["lost"] == [1,0,1]
    return dict(role="early_cold", transfer="CL2063 carry", controls=list(ROLES), pins=pins(files))


def verify(files):
    record = checked(LOCK, files)
    assert record == decision()


if __name__ == "__main__":
    save(LOCK, decision())
    print(pins([LOCK]))
