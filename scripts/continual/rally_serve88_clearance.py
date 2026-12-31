"""CL2088. Independent shadow of every responsive prefix at the native substep clock."""
from pathlib import Path
import sys
import numpy as np

from . import rally_serve88_response as responsive
from .rally_serve88_response import ROOT, history, source

OUTPUT = ROOT / "clearance.json.gz"


def run():
    from . import rival_clearance as witness
    files = {Path(__file__)}
    data = source.checked(responsive.OUTPUT,files)
    ready = source.read("earlier",0,files)["ready"]
    rows = []
    with witness.court(ready, files) as (w, a, cad, counters):
        for desc in data["rows"]:
            panel, i = desc["index"]
            observed = history.read(Path(desc["path"]))
            assert observed["pins"].items() <= data["pins"].items()
            record = observed["record"]
            p = source.offer(source.read(panel,i,files))[0]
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
                replies = [e for e in a.events if e["kind"]=="legal_return" and e["side"]==-1]
                assert len(replies) == int(record["answered"])+1
                proofs = dict(count=dict(closing=record["returns"]),
                              stats=dict(near_score_times=stamps, answered=len(record["placements"]["delivered"])-1))
                report = monitor.report(a, proofs)
                rows.append(dict(index=desc["index"], **report))
                print(panel, i, report["n"], len(report["overlap"]), round(history.cpu(), 2), flush=True)
            finally:
                a.sample_clearance(False)
    source.save(OUTPUT, files, rows=rows)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run()
