"""CL2133. Assess timing support before any larger comparison."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import long_rally133_late as trial, long_rally133_timing as timing
from .long_rally133_late import source,early,live,match,read,write,ROOT,TRAIN,shadow,update

OUT = ROOT/"development.json.gz"


def reissue(models,prior,limits,row,outcome,obs):
    p = row["public"]
    player = timing.Player(models,prior,limits,p["f"],p["prev"],p["last"])
    step,lo,hi = limits
    actual,old = (outcome["options"][k] for k in ("fresh","old"))
    ref = np.asarray(p["ref"])
    sent = 0
    for k,q in enumerate(actual["q"]):
        packet = obs[k][1] if k<=outcome["start"] else None
        u = player.step(packet,q,ref,old["tape"][k])
        np.testing.assert_allclose(u,actual["tape"][k],rtol=0.,atol=1.e-8)
        ref = np.clip(ref+step*u,lo,hi)
        sent += 1
    assert player.use is True
    return sent


def run():
    files = {Path(__file__),timing.PLAN,Path(timing.__file__)}
    read(update.FIT,files)
    read(trial.PILOT,files)
    seen = {s["key"] for s in read(TRAIN,files)["rows"]}
    seen.update(s["key"] for s in read(ROOT/"pilot-pilot.json.gz",files)["rows"])
    prior = live.load(files)
    models = update.load(files)
    rows,quiet = [],[]
    with match.native(files) as court:
        for case in source.cases(source.DEV,files,seen):
            row,_,tape,obs = case
            p = row["public"]
            player = timing.Player(models,prior,court.limits,p["f"],p["prev"],p["last"])
            for j,(_,packet,q,ref) in enumerate(obs):
                u = player.step(packet,q,ref,tape[j])
                if player.use:
                    break
                np.testing.assert_array_equal(u,tape[j])
            if not player.use:
                quiet.append(dict(index=row["index"],branch=row["branch"],key=row["key"],
                                  reason="timing" if player.info else "sight",won=row["won"]))
                continue
            assert j<row["n"],(row["index"],j,row["n"])
            result = trial.evaluate(court,prior,models,case,j)
            assert timing.support(result["options"]["fresh"]["info"])
            subset = {k:result["options"][k] for k in ("old","fresh")}
            shadow.measure(court,case[1],subset,46)
            result["reissued"] = reissue(models,prior,court.limits,row,result,obs)
            rows.append(result)
            if len(rows)%30==0:
                early.report(rows,False)
    early.report(rows)
    print("untouched",len(quiet),"wins",sum(s["won"] for s in quiet),flush=True)
    write(OUT,files,rows=rows,quiet=quiet,limits=court.limits,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
