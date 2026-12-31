"""CL2124. Replay archived public prefixes and one physical reply under the frozen movement."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import ascent_look124_check as cuts
from .ascent_look124_check import ROOT,checked,save,live

PANELS = {"random_ref":("transfer","reference"),"recent":("practice","carry"),
          "new":("practice","carry")}
SCHEDULE = {"stock":(False,0.),"learned":(True,0.),
            "low":(False,-.001),"low_learned":(True,-.001),
            "high":(False,.001),"high_learned":(True,.001)}


def once(base):
    class First(live.extend(base)):
        pending = None

        def cue(self,t,ref,f):
            do_change = self.pending
            self.pending = None
            super().cue(t,ref,f)
            if do_change:
                assert self.ascent_reading is not None
            else:
                self.ascent_reading = None
    return First


def altered(fork):
    """Change hidden height once, after the shared first camera packet and command."""
    play,step = fork.play,fork.fork.step
    def run(court,capture,cad,saved,who,p,j,intervention,check):
        enabled,z = intervention
        first = True
        def shift(a,*args):
            nonlocal first
            if first and z:
                a.ball[2] += z
            first = False
            return step(a,*args)
        with patch.object(fork.fork,"step",shift):
            result = play(court,capture,cad,saved,who,p,j,enabled,check)
        assert not first
        return result
    return run


def audit(row,proof):
    assert row["index"]==proof["index"][1:]
    outputs = row["results"]
    changes = {}
    for k,label in enumerate(("stock","low","high")):
        name = "learned" if not k else label+"_learned"
        ref,active = outputs[label],outputs[name]
        assert ref["obs"][0]==outputs["stock"]["obs"][0]
        assert active["obs"][0]==ref["obs"][0]
        grade = proof["results"]["held"]["checks"][k]
        assert grade==[bool(ref["first"]["near_contact"]),ref["first"]["near_landed"]]
        diff = next((i for i,(l,r) in enumerate(zip(ref["action"],active["action"])) if l!=r),None)
        if diff is not None:
            assert ref["obs"][:diff+1]==active["obs"][:diff+1]
        else:
            assert ref==active
        changes[label] = diff
    assert changes["stock"]==proof["change"]
    endpoints = []
    for label,arm in (("stock","held"),("learned","drive")):
        result = outputs[label]
        local = proof["results"][arm]
        g = local["grades"][0]
        n = min(len(result["obs"]),len(local["q"]),int(g["approach"][0]*60.))
        endpoints.append(n)
        assert result["first"]["near_landed"]==g["win"]
        np.testing.assert_allclose(local["tape"][:n],np.array(result["action"])[:n,:5],
                                   atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(local["q"][:n],[o[2] for o in result["obs"][:n]],atol=1.e-7,rtol=0.)
    row.update(flight=proof["flight"],change=changes["stock"],changes=changes,n=min(endpoints),
               signal=proof["signal"],static=proof["results"]["drive"]["checks"][:3])


def run(panel):
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as opponent
    from . import intercept_games as current, rival_reply45_fork as fork
    from . import rally_continuation95 as base, rally_random100 as test
    stage,role = PANELS[panel]
    job,field = base.job,base.parent
    root = base.ROOT if panel=="recent" else test.ROOT
    files = {Path(__file__), Path(cuts.__file__), Path(fork.SPEED.__file__).with_suffix(".cpp")}
    files.update(Path(m.__file__) for m in (witness,witness.W,witness.N,opponent,current,fork,fork.fork,
            fork.motion,base,test,field,base.speed,job,job.field,job.guard,job.game,fork.SPEED,
            fork.SPEED.court_speed,fork.original.pressure,fork.original.pressure.clearance))
    cuts.lock(files)
    files.add(ROOT/"REPLY.md")
    source = checked(cuts.FILES[stage],files)
    examples = [r for r in source["rows"] if r["index"][0]==panel and r["change"] is not None and
                (stage=="transfer" or (r["results"]["drive"]["checks"][0][1] and
                                      not r["results"]["held"]["checks"][0][1]))]
    assert examples
    rates = live.load(files)
    stock = current.game.game.cap.opening
    target = fork.target_map
    groups = {tuple(r["index"][1:]) for r in examples}
    def eligible(game,p,offset):
        return {k:v for k,v in target(game,p,offset).items()
                if v[1]=="high_front" and (i,p["point_index"],v[0]) in groups}
    rows = []
    trial = once(base.high.extend(field.source.Controller) if role=="reference" else base.Controller)
    ready = job.read(root/f"{role}-0.json.gz")["ready"]
    scope = base.court if root==base.ROOT else test.declared().court
    with (scope(role) as (_,history,model,locked),fork.SPEED.enabled(),
          job.field.court(ready) as (court,capture),job.guard.supported() as missing,
          base.speed.enabled(court,capture,image_mib=128) as (camera,counts),
          closing(witness.W.motor.C.core.arena(detail="cad")) as shadow,
          patch.object(fork,"target_map",eligible),patch.object(fork,"play",altered(fork))):
        files.update(map(Path,locked))
        cad = witness.W.CourtClearance(shadow.model,articulated=True)
        stock.geometry(cad.model,"stock")
        assert court[0].model.nq==cad.model.nq
        (((arms,opening),balance),wide) = model
        options = {} if role=="reference" else {"wide_skill":wide}
        ordinary = job.player(role,history)
        for i in range(24):
            path = root/f"{role}-{i}.json.gz"
            files.add(path)
            data = job.read(path)
            assert data["pins"]==locked and data["before"]==job.state(ordinary)
            who = trial(ordinary,*arms,opening=opening,balance=balance,response="hold",
                        ascent=rates,**options)
            prior_absent = len(missing)
            block = fork.game(court,camera,cad,who,data,SCHEDULE)
            for row in block:
                offset = sum(len(p["obs"]) for p in data["game"]["points"][:row["index"][1]])
                for result in row["results"].values():
                    result["start_at_cue"] = result["cues"][0]["tick"]-offset
                audit(row,examples[len(rows)])
                rows.append(row)
            assert data["after"]==job.state(ordinary)
            assert data["absent"]==missing[prior_absent:]
            print(panel,i,len(rows),round(process_time(),1),flush=True)
        assert len(rows)==len(examples)
    save(ROOT/f"reply-{panel}.json.gz",files,rows=rows,cache=dict(counts),inherited_absent=missing)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
