"""CL1911. Freeze the learned readout by practice score, prior to reissue."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/cl1911_third_cycle")
PICK = ROOT/"choice.json"
MODEL = ROOT/"shared.json.gz"
PLAN = ROOT/"CHOICE.md"
BASE = Path("artifacts/cl1908_motor_rehearsal/rehearsal.json.gz")


def select(fits):
    scores = {k:np.asarray(f["scores"]).mean(axis=0) for k, f in fits.items()}
    best = max(fits, key=lambda k:(scores[k].max(), int(k)))
    for k, s in scores.items():
        assert fits[k]["w"] == fits[k]["finalists"][s.argmax()]
    return dict(count=int(best), w=fits[best]["w"], score={k:float(s.max()) for k, s in scores.items()})


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == "d8a066af0a61eed4b122dffbe5c5bf9d07a317af016786108de16ae3fe2026f9"
    model = json.loads(gzip.decompress(MODEL.read_bytes()))
    info = select(model["fits"])
    info["phaseWeights"] = json.loads(gzip.decompress(BASE.read_bytes()))["w"]
    info["pins"] = {str(p):sha256(p.read_bytes()).hexdigest() for p in (BASE, PLAN, MODEL)}
    with PICK.open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write("\n")
    print(model["cpu"], info["count"], info["score"], info["w"])


if __name__ == "__main__":
    main()
