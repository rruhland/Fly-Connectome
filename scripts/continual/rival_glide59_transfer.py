"""Check the no-center result on a different prior edge roster."""
from pathlib import Path
import json
import gzip
import sys
from unittest.mock import patch

from . import rival_glide59_audit as audit, rival_transit53_read as records
from .rival_glide59_audit import match, reference, ROOT, job


def run():
    files={ROOT/"TRANSFER.md",ROOT/"AUDIT.md",job.PLAN,Path(__file__),Path(job.__file__),
           Path(audit.__file__),Path(job.model.__file__),Path(records.revision.__file__),
           Path(records.revision.optics.__file__),Path(job.stop.__file__),Path(job.pilot.shadow.__file__)}
    prior,_=records.trained(files)
    with patch.object(records,"GAMES",ROOT.parent/"cl2028_rival_fresh"):
        estimates=records.panel("carry",files,prior)
    _,(_,_,library,pins)=reference.stock.pressure.load("earlier")
    files.update(map(Path,pins))
    prefix=ROOT.parent/"cl2047_rival_clear/carry.json.gz"
    files.add(prefix)
    baseline=json.loads(gzip.decompress(prefix.read_bytes()))
    assert match.pins(baseline["pins"])==baseline["pins"]
    rows=[]
    with match.native(files) as court:
        for (case,body,params),sample,orig in zip(reference.inputs("carry",files),
                   estimates["rows"],baseline["rows"],strict=True):
            assert sample["index"]==reference.index(case[-1])==orig["index"]
            assert params[0].tolist()==sample["predictions"]["prior"]
            row=audit.outer(court,case,body,params,library,sample["predictions"])
            grades=orig["results"]["support"]["grades"] if "results" in orig else orig["grades"]
            assert row["results"]["base"]["grades"]==grades
            assert row["results"]["base"]["grades"][0]["win"]==sample["legal"]
            rows.append(row)
            print(len(rows),row["index"]," ".join("".join("W" if g["win"] else
                        "+" if g["hit"] else "-" for g in r["grades"]) for r in row["results"].values()),
                        round(row["results"]["warm"]["clearance"]["minimum"]*1000,3),
                        round(match.env.cpu(),1),flush=True)
        assert len(rows)==26
        match.store(ROOT/"carry.json.gz",files,rows=rows,estimates=estimates,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(8600)
    run()
