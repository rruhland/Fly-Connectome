"""CL2016. Run the one follow-up on every earlier archive as development."""
from pathlib import Path
import sys

from . import rival_cushion_sustain as sustain
from .rival_cushion_trial import ROOT, metrics, native, pilot, transfer

PLAN = ROOT/"SUSTAIN.md"
LOCK = "f63b847f3f9d553dbf1d5709b8bbc4f7ecf8d85ff18f15e298aa1469644e51a0"
OUT = ROOT/"sustain.json.gz"


def run():
    assert __debug__ and native.pins([PLAN])[str(PLAN)] == LOCK
    files = {Path(__file__), PLAN}
    model = sustain.library(files)
    results = {}
    with native.court(files) as court:
        for panel in ("development", *transfer.PANELS):
            old = metrics.trial.checked(ROOT/f"{panel}.json.gz", files)
            prior = {tuple(r["index"]): r for r in old["rows"]}
            records = []
            for ((_, _, state), p, t, m, _), events in transfer.inspect(panel, files):
                key = m["i"], m["p"], m["j"]
                if key not in prior:
                    assert not events
                    continue
                r = prior.pop(key)
                if "rim" not in r["first"]:
                    continue
                candidate = pilot.grade(court, state, p, t, m, model, ("sustain",), factory=sustain.Sustained)
                assert candidate["results"]["stock"] == r["results"]["stock"]
                result = candidate["results"]["sustain"]
                if result != r["results"]["soft"]:
                    print(panel, end=" ")
                    pilot.describe(candidate)
                records.append(dict(index=key, result=result))
            assert not prior
            results[panel] = records
    native.store(OUT, files, results=results, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7900)
    run()
