"""CL1919. Preserve absolute positions on archived simulated Ready v3 format checks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import gap_evidence_review as tool, shaft_clock_export as export
from .gap_evidence import ROOT,RESULT,study


def main():
    paths = [RESULT,ROOT/"READY.md",Path(__file__),*(Path(m.__file__) for m in
             (tool,tool.public,tool.clock,tool.evidence,export,export.audit))]
    data = json.loads(gzip.decompress(RESULT.read_bytes()))
    records = []
    for r in data["examples"]:
        f = study.ROOT/r["role"]/r["panel"]/f'active-{r["i"]}.json.gz'
        paths.append(f)
        film, = json.loads(gzip.decompress(f.read_bytes()))
        sample = export.export(film)
        # A plausible synthetic survey from the first five visible blade detections.
        blade = np.median([d["face"] for d in film["detections"] if d["face"]][:5],0)
        sample["survey"]["blade"] = blade.tolist()
        if r["i"]==0 and r["panel"]=="speed" and r["role"]=="mixed":
            with (ROOT/"example.json").open("x") as fp:
                json.dump(sample,fp,allow_nan=False)
                fp.write("\n")
        actual = tool.sample(sample)
        records.append(dict(i=r["i"],panel=r["panel"],role=r["role"],from_file=actual,source=r["full"]))
    out = dict(records=records,pins={str(p):sha256(p.read_bytes()).hexdigest() for p in paths},cpu=process_time())
    with (ROOT/"format.json").open("x") as fp:
        json.dump(out,fp,allow_nan=False,default=lambda v:v.tolist())
        fp.write("\n")


if __name__=="__main__":
    main()
