"""CL1796. Interleaved, single-core comparison. Timings are never replay keys."""
import gzip
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns, thread_time_ns

import numpy as np

from . import side_fast_replay as replay
from .side_fast_replay import fast, side_mass, side_mix, ROOT


def sample(call):
    cpu = thread_time_ns()
    start = perf_counter_ns()
    result = call()
    elapsed = perf_counter_ns()-start
    thread = thread_time_ns()-cpu
    return result, (elapsed,thread)


def pairs(calls, warm, n, compare):
    raw = [[], []]
    for i in range(warm+n):
        results = [None, None]
        for k in (i%2, 1-i%2):
            results[k], times = sample(calls[k])
            if i >= warm:
                raw[k].append(times)
        compare(*results)
    return raw


def setup_equal(a,b):
    for x, y in zip(a,b,strict=True):
        assert np.array_equal(x,y)


def benchmark(state):
    from .side_play import offer
    old, new = state['readers']
    setup_equal(old.setup, new.setup)
    image, t = state['image'], state['stamp']
    forecast = side_mix.predict(old.history, t, old.setup[1])
    assert forecast is not None
    def read(reader):
        return offer(reader.read(t, image, None), 'moving')
    def prepare(kind):
        eye = kind()
        for i, (im, mark) in enumerate(state['views']):
            eye.read(i/30., im, mark)
        return eye.setup
    return dict(lookup=pairs((lambda:side_mix.locate(image, old.setup, forecast),
                              lambda:fast.locate(image, new.setup, forecast)),10,200,replay.same),
                read=pairs((lambda:read(old), lambda:read(new)),10,200,replay.same),
                setup=pairs((lambda:prepare(side_mass.Reader), lambda:prepare(fast.Reader)),
                            2,12,setup_equal))


def stats(data):
    def counts(x):
        y = np.asarray(x, dtype=float)*1.e-6
        return dict(n=len(y), over4=int((y>4.).sum()),
                    ms=np.percentile(y,[50,95,99,100]).tolist())
    def group(samples):
        return {kind:{mode:dict(wall=counts(data[:,i,:,0].ravel()),
                                cpu=counts(data[:,i,:,1].ravel())) for i,mode in enumerate(('prior','fast'))}
                for kind,data in ((k,np.asarray([s[k] for s in samples])) for k in samples[0])}
    return dict(overall=group(list(data.values())),
                per_seed={k:group([s]) for k,s in data.items()})


def archive(path, data):
    blob = (json.dumps(data, sort_keys=True, allow_nan=False, separators=(',',':'))+'\n').encode()
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == blob
    else:
        with path.open('xb') as f:
            f.write(gzip.compress(blob,mtime=0))


def main():
    import cv2
    from .side_mix_images import cpu, digest
    cv2.setNumThreads(1)
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus)==1, 'Use taskset to select one core'
    files = [Path(__file__), ROOT/'PROTOCOL.md',
             *(Path(m.__file__) for m in (fast,replay,side_mass,side_mix))]
    timings, scenes = {}, []
    for i in replay.IDS:
        row, state = replay.run(i, files)
        scenes.append(row)
        if i<24:
            timings[str(row['seed'])] = benchmark(state)
        print(i, 'verified', round(cpu(),2), flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    archive(ROOT/'comparison.json.gz', dict(scenes=scenes,pins=pins))
    results = stats(timings)
    print(results['overall'])
    output = dict(summary=results, timings=timings, cpu=cpu(), cpus=cpus,
                  python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                  comparison=digest(ROOT/'comparison.json.gz'))
    path = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'timing.json.gz'
    archive(path, output)


if __name__ == '__main__':
    main()
