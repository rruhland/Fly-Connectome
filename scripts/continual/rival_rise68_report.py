"""CL2068. Check archived comparisons, fresh optical continuations and height sensitivity."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import rival_rise68_score as score
from .rival_rise68_score import ROOT
from .rival_reversal_encoder import pins


def compare(data, original):
    from . import rival_reply45_score as judge
    labels = ("stock", "confirm")
    expected = {tuple(r["index"]): r for r in original["rows"] if not score.preserved(r)}
    rows, differences = [], []
    for item in data["rows"]:
        row = expected.pop(tuple(item["index"]))
        a, b = (item["results"][label] for label in labels)
        k = item["changed_at"]
        assert a["action"][:k] == b["action"][:k]
        assert a["action"][k] != b["action"][k]
        assert a["obs"][:k+1] == b["obs"][:k+1]
        current = {label: judge.extract(item["results"][label]) for label in labels}
        rows.append(dict(index=item["index"], actions=current))
        for label in labels:
            record = item["results"][label]
            y = score.output(row, label)
            result = y["grades"][0]
            if result["win"] != bool(current[label]["current"]):
                differences.append(dict(index=item["index"], role=label))
            n = min(len(y["q"]), row["n"], len(record["action"]))
            np.testing.assert_allclose(np.array(record["action"])[:n, :5], y["tape"][:n],
                                       rtol=0., atol=1.e-8)
    assert not expected
    return dict(n=len(rows), different_nominal=differences,
                **{label: judge.compare(rows, label) for label in labels})


def matched(data):
    from . import rally_reuse_score as metrics
    labels = ("stock", "confirm")
    pages = {k: [] for k in labels}
    for r in data["rows"]:
        n = min(r["n"], *(len(score.output(r, k)["q"]) for k in labels))
        for label in labels:
            y = score.output(r, label)
            pages[label].append(dict(actions=y["tape"][:n-1],
                                     obs=[[None, None, q] for q in y["q"][:n]]))
    return {k: metrics.motion([dict(points=points)]) for k, points in pages.items()}


def run():
    from . import rival_rise68_transfer as transfer, rival_reply45_score as judge
    files = {Path(__file__), *transfer.verify(), Path(transfer.__file__), Path(judge.__file__),
             Path(judge.metrics.__file__), Path(pins.__code__.co_filename)}
    reports, live = {}, {}
    cost = 0.
    for path in ("trials", "transfer"):
        data = score.read(path+".json.gz")
        files.add(ROOT/(path+".json.gz"))
        cost += data["cpu"]
        assert pins(data["pins"]) == data["pins"]
        for name, group in data["panels"].items():
            group_report = score.report(group)
            group_report["matched_motion"] = matched(group)
            reports[name] = group_report
            path = f"live-{name}.json.gz"
            responses = score.read(path)
            files.add(ROOT/path)
            assert pins(responses["pins"]) == responses["pins"]
            live[name] = compare(responses, group)
            cost += responses["cpu"]
    files.add(ROOT/"stress.json")
    stress = json.loads((ROOT/"stress.json").read_bytes())
    assert pins(stress["pins"]) == stress["pins"]
    checks = dict(development=score.gate({k: v for k, v in reports.items() if k != "stride"}),
                  transfer=score.gate({"stride": reports["stride"]}, (1, 0)))
    report = dict(local=reports, live=live, stress=stress["rows"], checks=checks, pins=pins(files),
                  cpu=cost+stress["cpu"]+process_time())
    with (ROOT/"summary.json").open("x") as fp:
        json.dump(report, fp, allow_nan=False, indent=2)
        fp.write("\n")
    print(checks, report["cpu"])


if __name__ == "__main__":
    run()
