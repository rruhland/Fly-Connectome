"""CL1203. Replay signed forecasts across a restart, then check bounded cost."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import perf_counter_ns,process_time

import numpy as np

from . import setup_review as tool,error_transfer as previous

ROOT = Path('artifacts/cl1203_setup_review')


def benchmark(memory,recordings):
    samples = []
    for _,tape in recordings:
        memory.reset()
        for _,u,q in tape:
            a,b = np.array(u),np.array(q)
            before = perf_counter_ns()
            memory.tick(a,b)
            samples.append((perf_counter_ns()-before)*1.e-6)
    return dict(n=len(samples),ms=np.percentile(samples,[50,95,99,100]).tolist())


def main():
    start = process_time()
    sources = [ROOT.parent/p/'results.json' for p in ('cl1200_frame_fit','cl1202_error_transfer')]
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(tool.__file__),Path(tool.held_frame.__file__),*sources}
    for src in sources:
        files.update(map(Path,json.loads(src.read_text())['pins']))
    log = tool.tool.logs.recorded()
    recordings = list(tool.tool.logs.read(StringIO(log)))
    memory,baseline = tool.Memory(),tool.tool.Profile()
    archive = json.loads(sources[1].read_text())['results']['carry']['scores']['current']
    expected = []
    lookup = previous.Lookup([])
    model = previous.model()
    for j,(name,tape) in enumerate(recordings):
        if j==10:
            restored = tool.Memory(json.loads(json.dumps(memory.save())))
        rows = memory.follow(tape)
        if j>=10:
            assert restored.follow(tape)==rows and restored.save()==memory.save()
            expected.extend(tool.turns.events(name,rows))
        linear = baseline.follow(tape)
        assert memory.linear.save()==baseline.save()
        q,u = (np.asarray([t[k] for t in tape]) for k in (2,1))
        for r,l,(key,x,y) in zip(rows,linear,previous.intervals(q,u),strict=True):
            assert r['linear']==l['prediction']
            pred = model.predict(x)
            ref = pred+lookup.read(key,model,'current')
            np.testing.assert_allclose(r['prediction'],ref,atol=1.e-12,rtol=0.)
            lookup.rows.append((key,x,y,pred))
            model.update(x,y)
    s = tool.turns.summary(expected)
    for k in ('all','held','early','turns','changed'):
        assert s[k]['n']==archive[k]['n'] and abs(s[k]['mae']-archive[k]['mae'])<1.e-12
        assert s[k]['false']==archive[k]['false'] and s[k]['correct']==archive[k]['correct']
    bench = tool.Memory()
    cold = benchmark(bench,recordings)
    benchmark(bench,recordings)
    assert len(bench.history)==tool.LIMIT
    full = benchmark(bench,recordings)
    result = dict(source=tool.tool.logs.SOURCE,digest=sha256(log.encode()).hexdigest(),
                  count=len(memory.history),updates=memory.linear.updates,forecast=s,
                  growing=cold,full=full,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(len(memory.history),memory.linear.updates,cold,full,result['cpu'])


if __name__=='__main__':
    main()
