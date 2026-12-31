"""CL2013. Resume at the independent full-motion check after the first observed stop."""
import sys
from pathlib import Path
import json
import gzip
import numpy as np
from . import rival_share_sample as sample,rival_share_select as selection
from .rival_share_sample import match,job,previous,ROOT


def run():
    panel="next"
    known=Path("artifacts/cl2007_rival_flight/next.json.gz")
    old=json.loads(gzip.decompress(known.read_bytes()))
    assert job.pins(map(Path,old["pins"]))==old["pins"]
    stock={tuple(r["index"]):r for r in old["rows"]}
    files={Path(__file__),ROOT/"RESUME.md",known,Path(sample.__file__),
           sample.PLAN,Path(sample.actor.__file__),Path(sample.actor.optics.__file__)}
    models=previous.context(files)
    methods=selection.transfer(files)
    rows=[]
    with match.native(files) as court:
        for case in sample.examples(panel,files):
            study=sample.movements(case,models,court,True,methods)
            if study is None:
                continue
            info,answers,cut,event=study
            used={u.tobytes():match.env.fixed(u) for u in answers.values()}
            grades=court.run(cut,dict(enumerate(used.values())))
            key=dict(zip(used,grades.values(),strict=True))
            results={k:key[u.tobytes()] for k,u in answers.items()}
            saved=stock.pop(tuple(info["index"]))
            before=results["fixed"]
            assert before["grades"]==saved["results"]["stock"]["grades"]
            np.testing.assert_allclose(before["q"],saved["results"]["stock"]["q"],rtol=0.,atol=1.e-7)
            p,t=case[1:3]
            n=min(len(before["q"]),info["n"])
            np.testing.assert_allclose(before["q"][:n],[o[2][:5] for o in p["obs"][t:t+n]],
                                       rtol=0.,atol=1.e-7)
            native=event["near_landed"]
            assert bool(before["grades"][0]["win"]!=native)==bool(saved["lost"])
            rows.append(dict(**info,result=results,native=native))
            print(panel,info["index"],[int(a["grades"][0]["win"]) for a in results.values()],flush=True)
        match.store(ROOT/(panel+".json.gz"),files,rows=rows,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()
