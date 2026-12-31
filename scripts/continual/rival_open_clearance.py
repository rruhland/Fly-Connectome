"""CL2024. Independent shadow of every responsive prefix at the native substep clock."""
from pathlib import Path
import sys
import numpy as np

from . import rival_open_response as responsive
from .rival_open_response import ROOT, base, matched

OUTPUT = ROOT / "clearance.json.gz"


def run():
    from . import rival_clearance as witness, rally_rebuild_pilot as save
    data = base.read(responsive.OUTPUT)
    assert data["pins"] == save.pins(data["pins"])
    files = {Path(__file__), responsive.OUTPUT, *map(Path, data["pins"])}
    capture = matched.trial.capture
    games = {k:list(capture.games(k, files)) for k in capture.PATHS}
    ready = base.read(ROOT.parent / capture.PATHS[1993] / "settle-0.json.gz")["ready"]
    rows = []
    with witness.court(ready, files) as (w, a, cad, counters):
        for desc in data["rows"]:
            panel, i = desc["index"]
            record = base.read(Path(desc["path"]))["record"]
            p = games[panel][i]["points"][0]
            a.launch(p["shot"], card=p["card"])
            a.partner.reset(seed=p["card"]["seed"])
            monitor = witness.Inspector(cad)
            w.W.guarded(a, monitor)
            try:
                for obs, cmd in zip(record["obs"], record["actions"], strict=True):
                    np.testing.assert_array_equal(a.joints[:5], obs[2])
                    _, _, end, cap, _ = a.exchange(np.array(cmd), w.W.motor.MP.FAR_COMMAND)
                    assert not cap
                assert end == record["done"]
                assert w.digest_json(a.events) == record["digest"]
                assert w.digest_json(a.point_placements()) == w.digest_json(record["placements"])
                stamps = [e["time"] for e in a.events if e["kind"] == "legal_return" and e["side"] == 1]
                assert len(stamps) == record["returns"]+1
                proofs = dict(count=dict(closing=record["returns"]),
                              stats=dict(near_score_times=stamps, answered=len(record["placements"]["delivered"])-1))
                report = monitor.report(a, proofs)
                rows.append(dict(index=desc["index"], **report))
                print(panel, i, report["n"], len(report["overlap"]), round(save.cpu(), 2), flush=True)
            finally:
                a.sample_clearance(False)
    save.store(OUTPUT, files, rows=rows)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run()
