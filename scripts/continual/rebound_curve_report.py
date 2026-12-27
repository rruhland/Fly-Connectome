"""CL1913. Stratify predictions by history, changes, time and setup omission."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import numpy as np
from . import rebound_curve as model

ROOT = Path("artifacts/cl1913_rebound_curve")
RESULT = ROOT/"results.json.gz"
PARTS = {"all":range(6),"first":[0],"later":range(1,6),"change":[2],"restored":[4],"repeat":[1,3,5]}


def evaluate(rows,scope):
    data = {}
    for part,indices in PARTS.items():
        sample = [r for r in rows if r["i"]%6 in indices]
        g = np.array([r["i"]//6 for r in sample])
        y = np.array([r["target"] for r in sample])
        errors = {k:np.abs(np.array([r[scope][k] for r in sample])-y) for k in model.MODES}
        leads = [r["lead"] for r in sample if r["lead"] is not None]
        data[part] = dict(offers=len(sample),early=sum(x>0 for x in leads),
                          median=np.median(leads) if leads else None,mae={k:x.mean() for k,x in errors.items()},
                          histories={k:[x[g==j].mean() for j in range(4)] for k,x in errors.items()},
                          omit={k:[(x-errors["carry"])[g!=j].mean() for j in range(4)] for k,x in errors.items()})
    return data


def main():
    rows = json.loads(gzip.decompress(RESULT.read_bytes()))["rows"]
    report = {k:{s:evaluate(r,s) for s in ("prior","now")} for k,r in rows.items()}
    pins = {str(p):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(model.__file__),RESULT)}
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(report=report,pins=pins),f,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write("\n")


if __name__=="__main__":
    main()
