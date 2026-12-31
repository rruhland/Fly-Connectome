"""CL2113. Aggregate movement and trajectory stability on archived native cuts."""
from pathlib import Path
import sys
import numpy as np

from . import high_drive113_stats as stats, high_drive113_fit as imitate
from . import high_drive113_check as cuts, high_drive113_smooth_check as soft
from .high_drive113_cases import ROOT, checked, save


def acquisition(files,training):
    base = [r["base"] for r in training]
    output = {"held":stats.describe(base)}
    for name in ("pilot","measured"):
        archive = checked(ROOT/f"{name}.json.gz",files)
        scored = archive["rows"]
        assert [r["index"] for r in training] == [r["index"] for r in scored]
        for label in (["choice"] if name=="pilot" else ["choice","reverse"]):
            picked = [r["results"][r["choice"] if label=="choice" else 3] for r in scored]
            upper = [u for r,u in zip(training,picked,strict=True) if r["fault"]]
            output[f"{name}_{label}"] = dict(**stats.describe([u["grade"] for u in picked]),
                upper=stats.describe([u["grade"] for u in upper]),
                gains=sum(r["saved"] for r in picked), losses=sum(r["lost"] for r in picked),
                early=sum(r["grade"]["win"] and r["early"] for r in picked),
                early_upper=sum(r["grade"]["win"] and r["early"] for r in upper),
                upper_timing_ms=stats.quantiles([r["delta"]*(1000./60.) for r in upper]))
    source = checked(imitate.OUT,files)["rows"]
    for i,name in enumerate(("imitation","other_panels")):
        selected = [r["trials"][i] for r in source]
        output[name] = dict(**stats.describe([u["grade"] for u in selected]),
              gains=sum(r["saved"] for r in selected),losses=sum(r["lost"] for r in selected))
    for name in ("motor","smooth-fit"):
        grade = checked(ROOT/f"{name}.json.gz",files)
        score = np.array(grade["score"])
        held = np.array(grade["held"])
        output[name] = dict(selected=grade["selected"],nominal=score[:,:,0].sum(1).tolist(),
                     stable=score.all(2).sum(1).tolist(),total=score.sum((1,2)).tolist(),
                     displaced=(held&~score[:,:,0]).sum(1).tolist())
    return output


def run():
    files = {Path(m.__file__) for m in (cuts,soft,stats,stats.metrics,imitate)}
    files.update([ROOT/"LOCK.md",Path(__file__)])
    all_rows = [checked(path,files)["rows"] for path in (cuts.TRAIN,cuts.VALID)]
    assert len({r["flight"] for rows in all_rows for r in rows})==sum(map(len,all_rows))
    history = acquisition(files,all_rows[0])
    tests = {}
    diagnosis = checked(ROOT/"diagnosis.json",files)
    active = "smooth" if "responsive smooth" in (ROOT/"LOCK.md").read_text() else "direct"
    for label,protocol in (("direct",cuts),("smooth",soft)):
        tests[label] = {}
        for stage,origin in zip(("practice","validation"),all_rows,strict=True):
            rows = checked(protocol.OUT[stage],files)["rows"]
            assert [r["flight"] for r in origin]==[r["flight"] for r in rows]
            by_group = stats.summary(rows)
            # Integral simulator ticks avoid losing exact five-read ties to floating-point drift.
            def early(row):
                held,drive = [row["results"][k]["grades"][0] for k in ("held","drive")]
                elapsed = 480.*(held["approach"][0]-drive["approach"][0])
                assert abs(elapsed-round(elapsed))<1.e-6
                return drive["win"] and round(elapsed)>=40
            by_group["early_legal_microsteps"] = sum(early(r) for r in rows if r["change"] is not None)
            stats.report(by_group)
            tests[label][stage] = by_group
    import gzip
    import json
    # Verify all remote dependencies with the products above and count one process per archive.
    archives = sorted(ROOT.glob("*.json.gz"))
    assert all(p in files for p in archives)
    cpu = sum(json.loads(gzip.decompress(path.read_bytes()))["cpu"] for path in archives)
    save(ROOT/"summary.json",files,history=history,tests=tests,active=active,replies=None,
         upstream_cpu=cpu+diagnosis["cpu"])


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
