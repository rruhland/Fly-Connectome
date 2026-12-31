"""CL2042. The retention comparison is to the exact CL2017 guarded baseline."""
from pathlib import Path
import json
from time import process_time
from . import rival_guarded_score as grade, rival_release42 as study

ROOT = study.ROOT


def checks(data, old, clearance, unsupported):
    measured = grade.relative(data["motion"], old["motion"])["measured"]
    return dict(complete=data["complete"]==24, above=data["above_two"]>=old["above_two"],
                median=data["median"]>=old["median"], zeros=data["zeros"]<=old["zeros"],
                clean=not clearance["games_affected"] and not unsupported,
                motion=max(measured["jerk"], measured["rapid_rate"])<=1.05)


def finish():
    t = process_time()
    files = {Path(__file__), Path(grade.__file__)}
    deltas = []
    results = {}
    for panel in study.pressure.PANELS:
        new, previous = [root / f"audit-{panel}.json" for root in (ROOT, study.stock.ROOT)]
        files.update([new, previous])
        report = json.loads(new.read_bytes())
        prior = json.loads(previous.read_bytes())
        for source in (report, prior):
            original = source.pop("pins")
            assert grade.pins(map(Path, original)) == original
            files.update(map(Path, original))
        d, old = report["data"], prior["data"]
        paired = report["paired"]["guarded"]
        diff = [x-y for x,y in zip(d["scores"], old["scores"], strict=True)]
        assert diff == [m["delta"] for m in paired["rows"]]
        deltas.extend(diff)
        ratio = grade.relative(d["motion"], old["motion"])
        tests = checks(d, old, report["clearance"], report["cost"]["unsupported"])
        results[panel] = dict(data=d, baseline=old["scores"], paired=paired,
                    clearance=report["clearance"], relative=ratio, checks=tests,
                    cpu=report["cost"]["play"]+report["cost"]["replay"]+report["cpu"])
        print(panel, tests, {k:v for k,v in paired.items() if k!="rows"}, ratio["measured"])
    trimmed = sum(deltas) - max(0, max(deltas))
    success = trimmed>0 and all(all(y["checks"].values()) for y in results.values())
    cost = sum(y["cpu"] for y in results.values())+process_time()-t
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(panels=results, combined=sum(deltas), trim=trimmed, retain=success,
                       cpu=cost, pins=grade.pins(files)), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    finish()
