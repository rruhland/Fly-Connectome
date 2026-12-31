"""Native comparison after distilling the shared preparation and movement."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_sensitivity as inspect
from .shared_reach138_cases import ROOT,read,write,prior

base,policy = inspect.base,inspect.policy


def run(version):
    files = {Path(__file__),Path(inspect.__file__),Path(policy.__file__)}
    read(ROOT/f"{version}.json",files)
    rows = read(ROOT/"first-pilot.json.gz",files)["rows"]
    observations = {t["key"]:t for t in inspect.practice(files)}
    heights = policy.update.load(files)
    _,_,banks = base.load(files,version)
    output = []
    with prior.match.native(files) as court:
        for r in rows:
            key = np.array(r["x"])
            code = banks[int(r["front"])].read(key[:6],key[6:11])
            variants = inspect.score(court,files,r,observations[r["key"]],heights,code)
            output.append(dict(index=r["index"],key=r["key"],proposal=code,options=variants))
            if len(output)%100==0 or len(output)==len(rows):
                print(len(output),{k:sum(t["options"][k]["won"] for t in output) for k in variants},
                      process_time(),flush=True)
    write(ROOT/f"{version}-pilot.json.gz",files,rows=output,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run(sys.argv[1])
