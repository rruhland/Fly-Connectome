"""CL1992. Development check of public evidence and guarded practice records."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys
from time import process_time

import numpy as np
from . import edge_return_guard as public, speed_curve_experiment as prior, edge_return_evidence as guard

practice = prior.p
bank = practice.bank
ROOT = Path("artifacts/cl1992_edge_return")


def save(name, result):
    with (ROOT/(name+".json.gz")).open("xb") as stream:
        encoded = json.dumps(result, allow_nan=False, separators=(",",":")).encode()
        stream.write(gzip.compress(encoded, mtime=0))


def pins(paths):
    return {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in [Path(public.__file__), Path(__file__), ROOT/"PROTOCOL.md", ROOT/"EVIDENCE.md", Path(guard.__file__),
                      practice.ROOT/"inputs.sha256", *paths]}


def marks(seed=198134, count=256, extra=False):
    """No genuine visual reversal. Earlier adversarial set plus higher noise."""
    rng = np.random.default_rng(seed)
    t = np.broadcast_to(np.arange(public.speed_curve.READS)/30., (count, public.speed_curve.READS))
    output = []
    noise = (0., .0005, .0014, .0025, .004) if extra else (0., .0005, .0014)
    for velocity in (0., -.12, .12):
        for sigma in noise:
            relative = t-rng.uniform(.23, .55, (count, 1))
            y = .13 + velocity*relative
            z = y-.022+relative*rng.uniform(.06,.23,(count,1))
            ball = y+rng.normal(0., sigma, y.shape)
            arcs = public.speed_curve.turns(t,ball,z)
            raw = arcs[:,0,2] > 0
            guarded = [x and guard.enough(t[i],ball[i],arcs[i,0,3]) for i,x in enumerate(raw)]
            output.append(dict(speed=velocity, sigma=sigma, n=count, raw=int(raw.sum()),
                               kept=int(sum(guarded))))
    return output


def replay(p, w, seed, scene, changed):
    row, history, _ = bank.cal.previous.trial(w,p,seed,scene,changed=changed,details=True,
                                              normalized=True)
    bank.cal.previous.verify(row)
    trace = public.speed_curve.Trace()
    for args in history:
        trace.observe(*args)
    original = trace.reading()
    return row, original, guard.filter_record(original, trace.points)


def check():
    start = process_time()
    old = marks()
    new = marks(199200, 384, True)
    source = practice.ROOT/"calibration-198100.npz"
    calibration = dict(np.load(source))
    seed = int(calibration["seed"])
    rng = np.random.default_rng(seed)
    ws = [prior.player(k).weights() for k in ("reset","desk","quick")]
    n = len(calibration["turns"])
    counts = np.zeros((2,2,2),int)
    for i in range(n):
        p = bank.cal.draw(rng,i%8,1)[0]
        w = ws[0 if i<n//2 else int(rng.integers(3))]
        key = 100*seed+10000+i
        row, raw, guarded = replay(p,w,key,key,i//8%3==2)
        assert row["power"] == calibration["power"][i]
        expected = calibration["turns"][i]
        if raw is None:
            assert not expected[:,:6].any()
            continue
        np.testing.assert_array_equal(expected[:,:6],raw.arcs)
        for j,a in enumerate(expected[:2]):
            if a[2]:
                keep = guarded is not None and guarded.arcs[j][2]>0
                counts[j,int(a[6]>0),int(keep)] += 1
    extra = marks(199201, 384, True)
    print(old,new,extra,counts,flush=True)
    save("evidence",dict(old=old,new=new,extra=extra,counts=counts.tolist(),cpu=process_time()-start,
                      pins=pins([source])))


def make(name):
    start = process_time()
    source = bank.PRACTICE if name=="practice" else bank.PILOT
    records = bank.read(source)["rows"]
    w = prior.player("curve").weights()
    retained = []
    for i,item in enumerate(records):
        row,raw,value = replay(item["params"][0],w,item["seed"],item["seed"],item["changed"])
        assert row["power"] == item["reference"]
        assert json.loads(json.dumps(bank.pack(raw))) == item["reading"]
        retained.append(bank.pack(value))
        if (i+1)%192==0:
            print(name,i+1,sum(v is not None for v in retained),round(process_time()-start,2),
                  flush=True)
    save(name,dict(rows=retained,cpu=process_time()-start,pins=pins([source])))


def load(name):
    source = bank.PRACTICE if name=="practice" else bank.PILOT
    previous = bank.read(source)["rows"]
    replacements = bank.read(ROOT/f"{name}.json.gz")["rows"]
    return [dict(r,reading=v) for r,v in zip(previous,replacements,strict=True)]


if __name__=="__main__":
    for name in sys.argv[1:]:
        if name not in ("guard","pilot","practice"):
            raise ValueError(name)
        check() if name=="guard" else make(name)
