"""Stress the prior under CL2098 shell feeds and native reactive replies."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

from . import new_matches98_match as match, witness_cost03_batch as batch
from .rally_continuation95 import court, job, proof, pressure, speed, ROLES

ROOT=Path("artifacts/cl2109_rally_boundary")
N=48


class Boundary(match.Study):
    @property
    def source(self):
        return match.feed.Source(super().source.study,self.starts,"shell")


def declared():
    return Boundary(ROOT,sys.modules[__name__],N,Path(__file__))


def launch():
    study=declared()
    if sys.argv[1]=="seal":
        study.seal()
    elif sys.argv[1]=="play":
        original=job.game.write
        def save(path,row):
            original(path,row)
            print(row["i"],row["role"],row["game"]["returns"],
                  row["after"]["n"],round(row["cpu"],2),flush=True)
        with patch.object(job.game,"write",save):
            study.play()
    elif sys.argv[1]=="verify":
        key=sys.argv[2]
        origin=process_time()
        with batch.enabled() as measures:
            record=study.verify(key)
        files=[Path(batch.__file__),Path(batch.__file__).with_suffix(".cpp")]
        match.write_once(ROOT/f"panel-{key}.json",dict(**record,batch=measures,
            cpu=process_time()-origin,pins=match.native.pins(files)))
        print(key,record["median"],record["totals"],measures,flush=True)
    else:
        raise ValueError("select seal, play or verify")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    launch()
