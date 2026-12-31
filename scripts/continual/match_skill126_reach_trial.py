"""Compare immediate and revised use of both fitted arm configurations."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import match_skill126_reach as extension
from . import match_skill126_trial as test
from .match_skill126_trial import match, live, ROOT, read, write, PRACTICE, archive

OUT = ROOT/"reach-development.json.gz"


def run():
    files = {Path(__file__)}
    read(ROOT/"reach.json",files)
    prior = live.load(files)
    models = extension.load(files)
    rows = read(test.DEV,files)["rows"]
    acquired = read(PRACTICE,files)
    seen = {r["key"] for r in acquired["rows"]}
    with match.native(files) as court:
        for i,(row,case) in enumerate(zip(rows,archive.source(archive.DEVELOP,files,seen),strict=True),1):
            info,state,tape,obs = case
            assert info["key"] == row["key"]
            p = row["public"]
            args = models, prior, court.limits, p["f"],p["prev"],p["last"]
            drives = {mode:extension.Drive(*args,early=mode=="early") for mode in ("early","later")}
            results = court.run(state,{name:test.actor(d,p,tape) for name,d in drives.items()})
            for name,d in drives.items():
                result = results[name]
                result["reads"] = d.reads
                assert len(d.reads)==1+int(d.early)
                if not d.early:
                    np.testing.assert_array_equal(result["tape"][:4],tape[:4])
                    np.testing.assert_array_equal(result["q"][:5],row["options"]["old"]["q"][:5])
                else:
                    np.testing.assert_array_equal(result["q"][0],row["options"]["old"]["q"][0])
            row["options"].update(results)
            if not i%60:
                test.totals(rows[:i])
    test.totals(rows)
    for row in rows:
        row["options"] = {name:row["options"][name] for name in ("early","later")}
    write(OUT,files,rows=rows,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(9000)
    run()
