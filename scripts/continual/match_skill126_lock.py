"""Check exact support and lock the acquired policy before verification."""
from pathlib import Path
from time import process_time
import numpy as np

from . import match_skill126_live as player
from .match_skill126_cases import ROOT,write,read,live
from .match_skill126_trial import DEV
from .match_skill126_lead_trial import OUT as UPPER

LOCK = ROOT/"lock.json"
PLAN = ROOT/"TRANSFER.md"


def lock():
    files = {Path(__file__),PLAN}
    prior = live.load(files)
    skill = player.load(files)
    d,h = read(DEV,files),read(UPPER,files)
    lead = {r["key"]:r for r in h["rows"] if abs(r["activation"][0])>=player.LATERAL}
    choices = []
    for row in d["rows"]:
        key = row["key"]
        p = row["public"]
        modes = row["options"]
        role = "old"
        if key in lead:
            role = "rear"
            event = lead.pop(key)
            assert modes["old"]["grades"]==event["options"]["old"]["grades"]
            result = event["options"][role]
        else:
            limits = np.asarray(d["limits"])
            actor = player.Revision(skill,prior,limits,p["f"],p["prev"],p["last"])
            ref = np.array(p["ref"])
            for k,x in enumerate(p["x"]):
                command = actor.step(x,modes["old"]["q"][k],ref,modes["old"]["tape"][k])
                ref = np.clip(ref+limits[0]*np.asarray(command),*limits[1:])
            if actor.use:
                role = "timed"
                np.testing.assert_allclose(command,modes[role]["tape"][4],rtol=0.,atol=1.e-9)
            result = modes[role]
        choices.append(dict(key=key,index=row["index"],use=role,old=modes["old"]["grades"],new=result["grades"]))
    assert not lead
    for k in ("rear","timed","old",None):
        rows = [r for r in choices if k is None or r["use"]==k]
        print(k,len(rows),[(sum(r[t][0]["win"] for r in rows),
            sum(all(v["win"] for v in r[t]) for r in rows)) for t in ("old","new")])
    write(LOCK,files,choices=choices,limit=skill.fence,cpu=process_time())


if __name__=="__main__":
    lock()
