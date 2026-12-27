"""CL1863. Verified responsive play and chronological policy comparison."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from . import arc_choice_play as study, arc_choice_fit as practice
from .arc_choice_fit import policy, reader, ROOT
from .arc_choice_play import original, pair, old, governor, sessions

verifier = original.original
FREEZE = ROOT/"lock.json"
RESULT = ROOT/"results.json.gz"


def inputs():
    return [Path(__file__), ROOT/"EVALUATION.md", practice.FIT, *practice.inputs(),
            *study.inputs(), *(Path(m.__file__) for m in (old,verifier,verifier.base.checkup,governor,
                                                          governor.verify,verifier.quality))]


def models():
    saved = reader.read(practice.FIT)
    assert reader.pins(map(Path,saved["pins"]))==saved["pins"]
    return {k:(np.array(m["x"]),np.array(m["y"])) for k,m in saved["models"].items()}


def request_models(releases, learned):
    out = [{} for _ in releases]
    for role in policy.ROLES:
        channel = "height" if role=="height" else "balance"
        def only(record):
            k, possibilities = record
            return k, lambda selected:possibilities[selected][channel]
        requests = (only(record) for record in releases)
        decisions = policy.history(learned[channel],requests,role)
        for item,decision in zip(out,decisions,strict=True):
            item[role] = decision
    return out


def run(i, fit, constants, files, play, sim):
    records, receipts, states = [], [], []
    for mode in study.MODES:
        with study.config(i,mode,fit):
            r, proof, _, state = old.verify(i,study.mode(i),files)
        assert not proof["removed"] and r["seed"]==study.FIRST+i
        records.append(r)
        receipts.append(proof["cpu"])
        states.append(state)
    a,b = records
    np.testing.assert_array_equal(states[0],states[1])
    changed = verifier.prefix(a,b)
    result = dict(i=i, seed=a["seed"], first=changed, costs=receipts)
    if i>=24:
        for row in records:
            assert row["level"] is None and not any(t["started"] for t in row["trace"])
        assert changed is None
        return result,None
    key = practice.key(a)
    np.testing.assert_array_equal(key, practice.key(b))
    lessons = {k:practice.lesson(r) for k,r in zip(study.MODES, records, strict=True)}
    with study.config(i,"landing",fit):
        p = old.mechanics(i,a,constants)
        law = np.asarray(json.loads(sessions.base.player.FIT.read_bytes())["w"])[None]
        typical = sessions.base.checkup.check_motor(i,"active",a,p,states[0],law,play,sim)
    with study.config(i,"governed",fit):
        alternate = governor.verify.reconstruct(i,"governed",b,states[1],p,fit,play,sim)
    end = min(next((j for j,t in enumerate(r["trace"][16:]) if t["stopped"]),59) for r in records)
    for k,r,info in zip(study.MODES,records,(typical,alternate),strict=True):
        result[k] = verifier.record(r, info, end)
        assert reader.grade(r)["n"]==result[k]["n"]
        result[k]["readout"] = {name:asdict(z) for name,z in lessons[k].items()}
    result["key"] = key
    return result,(key,lessons)


def aggregate(rows, role):
    def take(r):
        return r["choice"][role]["action"]
    chosen = [r[take(r)] for r in rows]
    scores = np.array([v["n"] for v in chosen])
    sensed = np.array([v["readout"]["balance"]["powers"] for v in chosen])
    diff = scores-np.array([r["landing"]["n"] for r in rows])
    change = diff.reshape(-1,4).sum(1)
    comparable = [d["motion"]["tail"] for r,d in zip(rows,chosen,strict=True)
                  if all(r[k]["motion"] and r[k]["motion"]["tail_frames"]==15 for k in study.MODES)]
    return dict(**{k:sum(t[k] for t in chosen) for k in ("n","floor","high","strong","rises")},
                scores=scores, reach=(scores[:,None]>=np.array([1,2,3,4,8])).sum(0),
                median=np.median(scores), gained=np.maximum(0,diff).sum(), lost=np.maximum(0,-diff).sum(),
                displaced=np.sum((scores==0)&(diff<0)), groups=change, omit=diff.sum()-change.max(),
                slots=scores.reshape(-1,4).sum(0), tail=[len(comparable),np.mean(comparable) if comparable else None],
                optical_mae=abs(scores-sensed).mean(),
                selected=[r["seed"] for r in rows if take(r)=="governed"],
                moved=[r["seed"] for r in rows if take(r)=="governed" and r["first"] is not None],
                motion=verifier.continuity(chosen,"motion"), matched=verifier.continuity(chosen,"matched"))


def main():
    assert reader.pins(inputs())==json.loads(FREEZE.read_bytes())
    files = [*inputs(), FREEZE]
    fit = governor.screen.weights()
    constants = old.archive.sim.constants()
    learned = models()
    rows, holds, requests = [], [], []
    with pair.runtime() as (play,sim):
        for i in study.SLOTS:
            row, offer = run(i,fit,constants,files,play,sim)
            if offer is None:
                holds.append(row)
            else:
                rows.append(row)
                requests.append(offer)
                if len(requests)==4:
                    decisions = request_models(requests,learned)
                    for r,d in zip(rows[-4:],decisions,strict=True):
                        r["choice"] = d
                    requests = []
            print("Verified",i,pair.cpu(),flush=True)
    assert len(rows)==24 and len(holds)==4
    results = {k:aggregate(rows,k) for k in policy.ROLES}
    generation = sum(sum(r["costs"]) for r in rows+holds)
    sessions.base.write(RESULT,dict(rows=rows,holds=holds,stats=results,pins=reader.pins(files),
                                    cpu=pair.cpu(),generation=generation))


if __name__=="__main__":
    if sys.argv[1:]==["lock"]:
        with FREEZE.open("x") as f:
            f.write(json.dumps(reader.pins(inputs()),sort_keys=True,indent=2)+"\n")
    else:
        main()
