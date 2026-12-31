"""CL2133. Matched native reissue after perception of an ascending ball."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import long_rally133_feedback as update,long_rally133_trial as early
from .long_rally133_trial import source,live,match,read,write,ROOT,TRAIN,shadow
PILOT = ROOT/"ascent-pilot.json.gz"


def detect(prior,forecast,obs):
    sight = update.Rising(prior,forecast)
    for j,o in enumerate(obs):
        if sight.step(o[1],o[2]) is not None:
            return j
    return None


def evaluate(court,prior,models,case,j,geometry=False):
    row,state,tape,obs = case
    p = row["public"]
    test = {k:update.Player(models,prior,court.limits,p["f"],p["prev"],p["last"],stale=k=="stale")
            for k in ("stale","fresh")}
    def issue(player):
        def call(k,q,ref):
            if k>=46:
                return np.zeros(5)
            return player.step(obs[k][1] if k<=j else None,q,ref,tape[k])
        return call
    versions = dict(old=match.env.fixed(tape),**{k:issue(p) for k,p in test.items()})
    results = court.run(state,versions)
    if geometry:
        shadow.measure(court,state,results,46)
    old = results["old"]["grades"][0]
    assert (old["win"],old["hit"])==(row["won"],row["hit"]),row["index"]
    for k,v in results.items():
        np.testing.assert_array_equal(v["tape"][:j],tape[:j])
        np.testing.assert_allclose(v["q"][:j+1],[o[2][:5] for o in obs[:j+1]],atol=1.e-7,rtol=0.)
        if k in test:
            v["info"] = test[k].info
            assert v["info"]["k"]==j
        v["q"] = v["q"][:46]
    return dict(row,options=results,start=j,track=[o[1] for o in obs[:j+1]])


def pilot():
    files = {Path(__file__),Path(shadow.__file__),Path(early.__file__)}
    read(update.FIT,files)
    older = {s["key"]:s for s in read(ROOT/"pilot-pilot.json.gz",files)["rows"]}
    seen = {s["key"] for s in read(TRAIN,files)["rows"]}
    prior = live.load(files)
    models = update.load(files)
    rows,quiet = [],[]
    with match.native(files) as court:
        for case in source.cases(source.FIRST,files,seen):
            row,_,_,obs = case
            previous = older.pop(row["key"])
            j = detect(prior,row["public"]["f"],obs)
            if j is None:
                quiet.append(row["key"])
                continue
            assert j<row["n"],(row["index"],j,row["n"])
            outcome = evaluate(court,prior,models,case,j)
            assert outcome["options"]["old"]==previous["options"]["old"]
            rows.append(outcome)
            if len(rows)%30==0:
                early.report(rows,False)
    assert not older
    early.report(rows)
    write(PILOT,files,rows=rows,quiet=quiet,limits=court.limits,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    pilot()
