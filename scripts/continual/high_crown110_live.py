"""CL2110. Restore the public player at each archived cue and play through one reply."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import high_crown110_probe as cuts
from .high_crown110_probe import ROOT, motor, checked, save


def once(base):
    """The second stroke always uses the inherited controller."""
    class Trial(motor.extend(base)):
        pending = None

        def cue(self,t,ref,f):
            change = self.pending
            self.pending = None
            super().cue(t,ref,f)
            if change:
                assert self.warning is not None and self.branch == "high_front"
            else:
                self.warning = None
    return Trial


def audit(live, local):
    assert live["index"] == local["index"][1:]
    both = live["results"]
    for arm, fragment in zip(("stock","learned"),("held","learned"),strict=True):
        r = local["results"].get(fragment,local["results"]["held"])
        first = both[arm]["first"]
        assert r["grades"][0]["win"] == first["near_landed"]
        assert r["grades"][0]["hit"] == bool(first["near_contact"])
        n = min(len(r["q"]), local["n"], len(both[arm]["obs"]))
        np.testing.assert_allclose(r["tape"][:n],np.array(both[arm]["action"])[:n,:5],atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(r["q"][:n],[x[2] for x in both[arm]["obs"][:n]],atol=1.e-7,rtol=0.)
    x,y = (both[k] for k in ("stock","learned"))
    diff = next((k for k,(u,v) in enumerate(zip(x["action"],y["action"])) if u!=v),None)
    if diff is None:
        assert x==y and "learned" not in local["results"]
    else:
        assert diff==local["at"] and x["obs"][:diff+1]==y["obs"][:diff+1]
    live.update(change=diff,flight=local["flight"],n=local["n"],signal=local["signal"])


def run(stage):
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as opponent
    from . import intercept_games as current, rival_reply45_fork as fork
    from . import rally_continuation95 as base, rally_random100 as test
    job = base.job
    root = base.ROOT if stage=="recent" else test.ROOT
    files = {Path(__file__), Path(cuts.__file__), Path(fork.SPEED.__file__).with_suffix(".cpp")}
    files.update(Path(m.__file__) for m in (witness,witness.W,witness.N,opponent,current,fork,fork.fork,
            fork.motion,base,test,base.speed,job,job.field,job.guard,job.game,fork.SPEED,
            fork.SPEED.court_speed,fork.original.pressure,fork.original.pressure.clearance))
    practice = stage=="recent"
    assert practice or stage=="new"
    local = checked(cuts.FILES["practice" if practice else "transfer"],files)
    examples = [r for r in local["rows"] if r["index"][0]==stage]
    rates = motor.load(files)
    stock = current.game.game.cap.opening
    target = fork.target_map
    def high_front(*args):
        return {k:v for k,v in target(*args).items() if v[1]=="high_front"}
    rows = []
    trial = once(base.Controller)
    ready = job.read(root/"carry-0.json.gz")["ready"]
    scope = base.court if practice else test.declared().court
    with (scope("carry") as (_,history,model,locked),fork.SPEED.enabled(),
          job.field.court(ready) as (court,capture),job.guard.supported() as missing,
          base.speed.enabled(court,capture,image_mib=128) as (camera,counts),
          closing(witness.W.motor.C.core.arena(detail="cad")) as shadow,
          patch.object(fork,"target_map",high_front)):
        files.update(map(Path,locked))
        cad = witness.W.CourtClearance(shadow.model,articulated=True)
        stock.geometry(cad.model,"stock")
        assert court[0].model.nq==cad.model.nq
        (((arms,opening),balance),skill) = model
        ordinary = job.player("carry",history)
        for i in range(24):
            path = root/f"carry-{i}.json.gz"
            files.add(path)
            data = job.read(path)
            assert data["pins"]==locked and data["before"]==job.state(ordinary)
            who = trial(ordinary,*arms,opening=opening,balance=balance,response="hold",
                        wide_skill=skill,crown=rates)
            block = fork.game(court,camera,cad,who,data,{"stock":None,"learned":True})
            for row in block:
                offset = sum(len(p["obs"]) for p in data["game"]["points"][:row["index"][1]])
                for result in row["results"].values():
                    result["start_at_cue"] = result["cues"][0]["tick"]-offset
                audit(row,examples[len(rows)])
                rows.append(row)
            assert data["after"]==job.state(ordinary)
            print(stage,i,len(rows),round(process_time(),1),flush=True)
        assert len(rows)==len(examples) and not missing
    save(ROOT/f"live-{stage}.json.gz",files,rows=rows,cache=dict(counts))


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
