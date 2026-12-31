"""CL1953. Equivalence against completed trials and independent calculations."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time

import numpy as np

from . import field_court as court, directional_response as dr, impact_law, sliding_impact

ROOT = Path("artifacts/cl1953_field_court")
OLD = Path("artifacts/cl1938_steady_sessions")
CURVES = Path("artifacts/cl1939_directional_response/results.json.gz")
DEG = 360./4096


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def recording_set():
    src = OLD/"results.json.gz"
    params, tapes, measured, hits, files = [], [], [], [], [src]
    for row in read(src)["rows"]:
        for name in ("rehearsal","broad"):
            path, = (OLD/name/row["panel"]).glob("*-" + str(row["i"]) + ".json.gz")
            film, = read(path)
            trace = film["trace"][16:]
            params.append(court.config(row[name]["params"]))
            tapes.append(np.rint(np.array([t["issued"] for t in trace])/DEG))
            measured.append([t["measured"] for t in trace])
            hits.append(np.array(row[name]["hits"]).reshape(-1,5))
            files.append(path)
    return np.array(params), np.array(tapes), np.array(measured), hits, files


def compare(p, u, expected_q, truth):
    world = court.Court(p)
    t0 = perf_counter()
    samples = world.advance(u,dense=True)
    elapsed = perf_counter()-t0
    q = np.concatenate((world.start[:,None,court.Q],samples[:,:-1,-1,court.Q]),axis=1)*DEG
    np.testing.assert_allclose(q,expected_q,rtol=0.,atol=1.e-8)
    hits = [court.contacts(a) for a in samples]
    count = 0
    errors = np.zeros(5)
    for a, b in zip(hits,truth,strict=True):
        np.testing.assert_allclose(a[:,:5],b,atol=1.e-8,rtol=0.)
        count += len(a)
        errors = np.maximum(errors,np.abs(a[:,:5]-b).max(axis=0,initial=0.))
    return dict(trials=len(q),recorded_reads=q.shape[0]*q.shape[1],accepted=count,
                encoder_degrees=float(np.abs(q-expected_q).max()),contact_max=errors.tolist(),
                seconds_dense=elapsed)


def signed_check(p,u):
    variant = np.array(read(CURVES)["curves"]["delay"])
    source = []
    for cfg in p:
        local = variant / variant[0,:,-1,None]*cfg[39:58:9,None]
        x = court.config(cfg,responses=local)
        x[106] = 0.
        source.append(x)
    output = court.Court(source).advance(u)[:,:,2:5]
    ref = []
    for cfg,a in zip(p,u,strict=True):
        origin, gain = cfg[111:114], cfg[39:58:9]
        du = np.diff(a[:,1:4],axis=0,prepend=origin[None])
        ref.append(gain*origin + dr.predict(du,variant/variant[0,:,-1,None]*gain[:,None]))
    np.testing.assert_allclose(output,ref,atol=1.e-8,rtol=0.)
    return dict(max_counts=float(np.abs(output-ref).max()),reads=output.size//3)


def speed_check(p,u):
    def law(x):
        return impact_law.calibration("both",x[109],1.9,.01)
    world = court.Court([court.config(x,law=law(x)) for x in p])
    samples = world.advance(u,dense=True)
    count, err = 0, np.zeros(7)
    with impact_law.runtime(sliding_impact) as replay:
        for x,a,b in zip(p,u,samples,strict=True):
            y, = replay(x[:142],a[None],law(x))
            expected = y[y[:,3]>0]
            predicted = court.contacts(b)
            np.testing.assert_allclose(predicted,expected,rtol=0.,atol=1e-8)
            count += len(expected)
            err = np.maximum(err,np.abs(predicted-expected).max(axis=0,initial=0.))
    return dict(max_by_column=err.tolist(),hits=count)


def bench(p,u,repeat=8):
    a = court.Court(p)
    b = a.fork()
    t0 = perf_counter()
    expected = a.advance(u)
    compact = perf_counter()-t0
    t0 = perf_counter()
    actual = np.stack([b.step(v) for v in u.transpose(1,0,2)],axis=1)
    calls = perf_counter()-t0
    np.testing.assert_array_equal(actual,expected)
    trials = []
    for _ in range(repeat):
        c = court.Court(p)
        t0 = perf_counter()
        for v in u.transpose(1,0,2):
            c.step(v)
        trials.append(perf_counter()-t0)
    return dict(lanes=len(u),reads=u.shape[1],batch_s=compact,step_s=calls,times=trials,
                step_hz=float(np.prod(u.shape[:2])/np.median(trials)))


def main():
    cpu = process_time()
    p,u,q,h,files = recording_set()
    assert len(p)==96
    records = compare(p,u,q,h)
    speed = speed_check(p,u)
    signed = signed_check(p,u)
    times = bench(p,u)
    inputs = [*files,CURVES,Path(__file__),ROOT/"PROTOCOL.md",court.CPP,
              court.CPP.with_name("fast_impact.cpp"),court.CPP.with_name("sliding_impact.inc"),
              *map(lambda m: Path(m.__file__).relative_to(Path.cwd()),
                   (court,dr,impact_law,sliding_impact))]
    pins = {str(path.resolve().relative_to(Path.cwd())):sha256(path.read_bytes()).hexdigest()
            for path in inputs}
    results = dict(records=records,speed=speed,signed=signed,times=times,
                   compile=subprocess.check_output(["c++","--version"],text=True).splitlines()[0],
                   flags=court.FLAGS,cpu=process_time()-cpu,pins=pins)
    print(json.dumps({k:v for k,v in results.items() if k!="pins"}))
    with (ROOT/"results.json.gz").open("xb") as stream:
        stream.write(gzip.compress(json.dumps(results,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
