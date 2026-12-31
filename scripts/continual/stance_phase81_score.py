"""CL2081. Chronological sensor reissue, paired outcomes, motion and stop checks."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import stance_phase81_live as app, ready_stance73_score as earlier
from . import sustain75_score as phase_score
from .stance_phase81_live import ROOT,old,phase,play,delivery

PILOT=ROOT/"pilot.json"
MATCH={"desk":"proxy-same","varied":"varied"}


def replay(label,groups,files):
    fitted,motor,w=app.weights()
    baseline={"groups":{mode:groups[k] for k,mode in app.COMPARISON.items()}}
    checked=earlier.check(baseline,fitted,motor)
    if label in MATCH:
        source=phase.ROOT/(MATCH[label]+".json.gz")
        files.add(source)
        previous=delivery.read(source)["groups"]["frozen"]
        for r,s in zip(groups["legacy"],previous,strict=True):
            for key in ("i","j","command","start","end","hits","combined","clearance"):
                assert r[key]==s[key],(r["i"],r["j"],key)
            np.testing.assert_allclose(r["observed_pitch"],s["observed_pitch"],atol=1.e-10,rtol=0.)
    for key in app.PHASE:
        for idx,r in enumerate(groups[key]):
            if r["j"]==0:
                stage=old.memory.Memory(fitted,key)
            assert stage.save()==r["trace"]
            setting=stage.propose()
            assert setting.tolist()==r["stance"]
            np.testing.assert_array_equal(play.initialization(setting),r["initial"])
            learner=app.player(None,w,setting)
            assert learner.brain.memory.save()==r["before"]
            reading,commands=earlier.audit.audit.reissue(r["log"],learner)
            assert commands==r["command"] and learner.brain.memory.save()==r["after"]==r["before"]
            assert json.loads(json.dumps(play.live.records.bank.pack(reading)))==r["reading"]
            drift=play.deflection(r["log"],reading)
            assert drift==r["measured_lateral"]
            stage.receive(drift,setting)
            assert stage.save()==r["retained"]
            signed=np.asarray(commands)[:,1:4]+setting
            assert np.max(abs(signed))<=34
            phase_score.check_bounds(r)
            for metric,h in (("combined",.045),("combined50",.05),("small",.025)):
                assert play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[metric]
            if r["j"]==0 and key not in ("legacy","carry"):
                assert r["command"]==groups["carry"][idx]["command"]
            checked+=len(commands)
    assert all([(r["i"],r["j"]) for r in group]==[(x["i"],x["j"]) for x in groups["carry"]]
               for group in groups.values())
    return checked


def inspect(groups):
    report=earlier.summarize({"groups":groups})
    report["all"]["axes"]={k:phase_score.axes(rows) for k,rows in groups.items()}
    report["all"]["targets"]={k:phase_score.targets(rows) for k,rows in groups.items()}
    for window,valid in (("all",lambda r:True),("later",lambda r:r["j"]>0)):
        current=report[window]
        for k in current["pairs"]:
            eligible=[(x,y) for x,y in zip(groups["carry"],groups[k],strict=True) if valid(x)]
            current["pairs"][k]["different_start"]=sum(x["stance"]!=y["stance"] for x,y in eligible)
            current["pairs"][k]["different_encoder"]=sum(x["log"][0][1]!=y["log"][0][1] for x,y in eligible)
        current["legacy_posture_effect"]=earlier.compare(
            [x for x in groups["earlier"] if valid(x)],[x for x in groups["earlier_frozen"] if valid(x)])
    report["by_offer"]={k:[earlier.audit.base.grade([x for x in rows if x["j"]==j])["combined"]
                         for j in sorted({x["j"] for x in rows})] for k,rows in groups.items()}
    return report


def run(label,files):
    src=ROOT/(label+".json.gz")
    files.add(src)
    record=delivery.read(src)
    groups=app.unpack(record)
    checked=replay(label,groups,files)
    report=inspect(groups)
    report.update(checked=checked,distinct_phase_trials=len(record["rows"]))
    if label=="varied":
        report["favorable"]=inspect({k:[r for r in rows if r["i"]>=16] for k,rows in groups.items()})
    print(label,checked,{k:r["combined"] for k,r in report["all"]["data"].items()},flush=True)
    return report,groups,record["cpu"]


def advance(results):
    pair=results["combined"]["all"]["pairs"]
    desk=results["desk"]["all"]["pairs"]
    def enough(k):
        _,b,c=pair[k]["combined"][:3]
        return b["net"]>=4 and b["omitted"]>0 and c["net"]>=0
    return dict(combined=all(enough(k) for k in ("legacy","frozen")) and
                pair["opposite"]["combined"][1]["net"]>0,
                desk=desk["frozen"]["combined"][1]["net"]>=2 and
                desk["frozen"]["combined"][2]["net"]>=1 and desk["earlier"]["combined"][1]["net"]>0)


def sources():
    return {Path(__file__),*(Path(m.__file__) for m in
             (app,earlier,earlier.audit,earlier.audit.audit,earlier.audit.base,phase_score))}


def pilot():
    t=process_time()
    files=sources()
    reports={}
    data={}
    cpu=0.
    for label in app.PANELS:
        reports[label],groups,elapsed=run(label,files)
        cpu+=elapsed
        if label!="desk":
            for key,rows in groups.items():
                data.setdefault(key,[]).extend(dict(r,i=r["i"]+(24 if label=="varied" else 0))
                                               for r in rows)
    reports["combined"]=inspect(data)
    checks=advance(reports)
    print("Combined",{k:r["combined"] for k,r in reports["combined"]["all"]["data"].items()},checks,flush=True)
    with PILOT.open("x") as out:
        json.dump(dict(panels=reports,advance=checks,pins=delivery.pins(files),
                       cpu=cpu+process_time()-t),out,separators=(",",":"),allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    pilot()
