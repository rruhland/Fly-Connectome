"""CL1981. Public practice histories on a responsive two-camera proxy."""
import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import speed_curve as public, speed_curve_calibration as cal
from . import rebound_error_score as old, field_drops as drops

ROOT = cal.ROOT
PRACTICE = ROOT/"practice.json.gz"
PILOT = ROOT/"pilot.json.gz"


def pack(obj):
    return None if obj is None else asdict(obj)


def collect(p,weights,seed,scene,shifted):
    row,history,_ = cal.previous.trial(weights,p,seed,scene,changed=shifted,details=True,normalized=True)
    cal.previous.verify(row)
    trace = public.Trace()
    for args in history:
        trace.observe(*args)
    reading = trace.reading()
    return row,reading


def build(seed, count, offers=6):
    rng = np.random.default_rng(seed)
    start = process_time()
    records = []
    prior = old.init("reset").weights()
    for i in range(count):
        key = rng.choice(8,p=[.245,.185,.16,.13,.12,.05,.06,.05])
        p = cal.draw(rng,key,offers)
        # Fresh setups and view-specific phases in each independent campaign.
        scene = 100*seed+20*i
        changed = i%5==3
        row,reading = collect(p[0],prior,scene,scene,changed)
        records.append(dict(params=p.tolist(),seed=scene,changed=changed,
                            index=int(key),reading=pack(reading),reference=row["power"]))
        if i%128==0 or i+1==count:
            print(i+1,sum(x["reading"] is not None for x in records),
                  sum(x["reference"] for x in records),round(process_time()-start,2),flush=True)
    files = [ROOT/"PROTOCOL.md",Path(__file__),Path(public.__file__),Path(cal.__file__),
             old.ROOT/"inputs.sha256",old.train.BASE]
    return dict(rows=records,seed=seed,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=("practice","pilot"))
    args = parser.parse_args()
    pilot = args.name=="pilot"
    path = PILOT if pilot else PRACTICE
    if path.exists():
        raise FileExistsError(path)
    result = build(198130 if pilot else 198101,384 if pilot else 1536)
    with path.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
