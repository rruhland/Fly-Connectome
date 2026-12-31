"""CL2124. Historical transfer cuts separated by physical release before any cue grading."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import ascent_look124_check as experiment
from .ascent_look124_check import ROOT,pilot,checked,save,match,old,sample,lock

RESERVE = dict(random_ref=(ROOT.parent/"cl2100_rally_random","reference"),
               field_ref=(ROOT.parent/"cl2077_rival_field","reference"),
               stride_ref=(ROOT.parent/"cl2063_rival_stride","reference"),**old.EXTRA)


def run():
    files = {Path(__file__),Path(experiment.__file__),Path(pilot.__file__)}
    lock(files)
    seen = {r["flight"] for r in pilot.practice(files)}
    training = seen.copy()
    excluded,rows = [],[]
    fitted = sample.high.load(files)
    bank = old.high.load(files)
    with match.native(files) as court:
        for row,state,_ in sample.cases(court,files,RESERVE,bank,fitted):
            key = row["flight"]
            if key in seen:
                excluded.append(dict(index=row["index"],flight=key,practice=key in training))
                continue
            seen.add(key)
            hold = match.env.fixed(np.array(row["tape"]))
            baseline = court.run(state,{"hold":hold},heights=(0.,))["hold"]["grades"][0]
            if row["index"][0]=="random_ref":
                assert row["landed"]==baseline["win"]
            rows.append(dict(**row,state={k:v.tolist() for k,v in state.items()},base=baseline))
            if len(rows)%10==0:
                print(len(rows),row["index"][0],round(process_time(),1),flush=True)
    save(experiment.VALID,files,rows=rows,excluded=excluded)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
