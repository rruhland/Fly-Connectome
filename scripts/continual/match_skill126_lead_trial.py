"""Native replay from recovery +8 with recorded arrival and separate arm histories."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import match_skill126_lead as lead
from . import match_skill126_trial as test
from .match_skill126_cases import ROOT, match, archive, write, read, PRACTICE, DEVELOP, live

PLAN = ROOT/"LEAD.md"
OUT = ROOT/"advance.json.gz"


def source(groups, files, seen):
    from hashlib import sha256
    import json
    files.update([PLAN,Path(__file__)])
    for name,roles in groups:
        folder = Path("artifacts")/name
        for role in roles:
            paths = [folder/f"{role}-{i}.json.gz" for i in range(48 if name.startswith("cl2109") else 24)]
            files.update(paths)
            incoming = archive.examples(paths,folder/f"{role}.json",folder/f"cuts-{role}.npz",files)
            for (_,start,state),p,t,m,_ in incoming:
                if not m["j"] or m["trial"]["high"]:
                    continue
                b = m["start"]
                n = match.check_start(p,m,t)
                assert n>4
                obs = p["obs"][t:t+46]
                a = p["actions"][t-1:t+46]
                view = dict(f=m["r"]["choice"]["f"],x=[o[1] for o in obs[:5]],
                            prev=p["obs"][t-1][2][:5],last=a[0][:5],q=obs[0][2][:5],ref=obs[0][3][:5])
                key = sha256(json.dumps(view,allow_nan=False).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                event = p["placements"]["delivered"][m["j"]]
                index = [name[2:6],role,m["i"],m["p"],m["j"]]
                row = dict(key=key,index=index,branch=m["trial"].get("branch","wait"),n=n,public=view,
                           won=bool(event["near_landed"]),hit=bool(event["near_contact"]))
                tape = np.zeros((46,5))
                tape[:len(a)-1] = np.array(a[1:])[:,:5]
                before = np.asarray(p["actions"][b:t])[:,:5]
                old = p["actions"][b-1][:5]
                yield (row,state,tape,obs),(start,p["obs"][b:t],before,old)


def advance(model, limits, prep, role):
    _,window,before,old = prep
    actor = lead.Advance(model,limits,role)
    step,lo,hi = limits
    ref,last = np.array(window[0][3][:5]),np.array(old)
    tape = []
    for (receipt,packet,q,r),old in zip(window,before,strict=True):
        u = actor.begin(receipt,packet,ref,last)
        if u is None:
            u = old
        tape.append(u)
        ref = np.clip(ref+step*u,lo,hi)
        last = u
    return actor,np.array(tape)


def sample(court,model,skill,case,prep,roles=("rear","front"),controls=True):
    row,state,tape,obs = case
    start,window,before,old = prep
    f = row["public"]["f"]
    actors = {"old":match.env.fixed(tape)}
    result = {}
    context = {}
    for name in roles:
        drive,u = advance(model,court.limits,prep,name)
        if drive.used is None:
            return None
        lead_count = len(u)-drive.used
        shifted,reason,q = court.advance(start,state,u)
        assert not reason,(row["index"],reason)
        np.testing.assert_allclose(q[:drive.used+1],[o[2][:5] for o in window[:drive.used+1]],rtol=0.,atol=1.e-7)
        actor = lead.Strike(drive,skill,f,q[-2],u[-1])
        def issue(k,measured,ref):
            if k>=46:
                return np.zeros(5)
            return actor.step(obs[k][1] if k<len(obs) else None,measured,ref,tape[k])
        r = court.run(shifted,{name:issue})
        result[name] = r[name]
        context[name] = dict(pre=u,q=q[:-1],revision=actor.revision)
    if controls:
        # All inherited commands, including any late optical revisions.
        def fixed_drive(actor):
            def issue(k,measured,ref):
                if k>=46:
                    return np.zeros(5)
                return actor.step(obs[k][1] if k<len(obs) else None,measured,ref,tape[k])
            return issue
        for name in roles:
            base,_ = advance(model,court.limits,prep,name)
            actors[name+"_at_cue"] = fixed_drive(lead.Strike(base,skill,f,row["public"]["prev"],row["public"]["last"]))
    result.update(court.run(state, actors))
    grade = result["old"]["grades"][0]
    assert (row["won"],row["hit"])==(grade["win"],grade["hit"])
    row.update(options=result,activation=drive.predicted,lead=lead_count,context=context,
               history=before,initial=[o[2][:5] for o in window])
    return row


def run():
    files = {Path(__file__)}
    read(test.DEV,files)
    read(ROOT/"reach-development.json.gz",files)
    rows = read(PRACTICE,files)["rows"]
    seen = {r["key"] for r in rows}
    model, skill = lead.load(files), live.load(files)
    answers = []
    with match.native(files) as court:
        count = 0
        for case,prep in source(DEVELOP,files,seen):
            count += 1
            row = sample(court,model,skill,case,prep)
            if row:
                answers.append(row)
                g = row["options"]
                print(len(answers),row["index"],row["branch"],row["lead"],
                    "".join("S" if all(a["win"] for a in v["grades"]) else "W" if v["grades"][0]["win"]
                         else "+" if v["grades"][0]["hit"] else "-" for v in g.values()),
                    round(process_time(),1),flush=True)
    test.totals(answers)
    write(OUT,files,rows=answers,n=count,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(9000)
    run()
