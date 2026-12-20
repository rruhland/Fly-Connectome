"""CL662 post-hoc. Compare forecast errors at identifiable future contacts."""
from pathlib import Path
from time import process_time
import numpy as np
from scripts.experimental import tt1065_rotary_transfer as body
from . import optical_exchange as job,visible_returns
from .optical_exchange import ROOT,worker,digest,model


def forecast(record,method):
    q = model.bus.pulses.sensor.encoder(np.array(record['history'][0][1]))
    plane = body.Arm().pose(q)[0,2]+.026
    out = {}
    for i,(x,*_) in enumerate(record['history']):
        value = method.update(i-4,x,plane)
        if value is not None:
            out[i] = value
    return out


def report():
    start = process_time()
    files = {ROOT/'results.json',Path(__file__),Path(job.__file__),Path(visible_returns.__file__),
             Path(body.__file__),body.MODEL,Path(model.bus.pulses.sensor.__file__)}
    data = worker._read(ROOT/'results.json')
    assert all(digest(k)==v for k,v in data['pins'].items())
    rows = []
    w = job.weights()
    for mode in ('normal','missing'):
        for i in range(4):
            for actor in ('learned','ballistic'):
                path = ROOT/mode/f'{actor}-{i}.json.gz'
                files.add(path)
                r = worker._read(path)['record']
                a,b = [forecast(r,m) for m in (job.Incoming(w),visible_returns.Flight())]
                prev = 0
                for e in r['tape']['events']:
                    if e['kind']!='contact':
                        continue
                    t = e['time']
                    # Closest common forecast issued at least 50 ms before contact
                    # with its latest exposure from this flight.
                    j = max((k for k in a.keys()&b.keys() if prev<=(k-4)/60 and k/60<=t-.05),default=None)
                    errors = []
                    if j is not None:
                        for p in (a,b):
                            dt,_,v = p[j]
                            errors.append([1000*(dt/60-t),*(v-e['incoming'])])
                    rows.append(dict(mode=mode,i=i,actor=actor,first=not prev,contact=t,
                                     write=j,errors=errors))
                    prev = t
    summary = []
    for first in (True,False):
        cases = [r for r in rows if r['first']==first]
        a = np.array([r['errors'] for r in cases if r['errors']])
        summary.append(dict(n=len(cases),matched=len(a),mae=np.mean(abs(a),axis=0).tolist(),
                            bias=np.mean(a,axis=0).tolist()))
    print(summary)
    worker._write(ROOT/'errors.json',dict(summary=summary,rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
