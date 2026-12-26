"""CL1387. Separate readout equivalence from availability of calibration state."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import ready_return as motor, ready_feedback_score as export
from .ready_return import STEP

ROOT = Path('artifacts/cl1387_ready_return')
MODES = ('supplied','learn','center','home','fixed','frozen')


def snapshot(m,r):
    o = np.rint(np.array(r['prefix']['origin'][1:4])/STEP)
    u = v = np.zeros(3)
    n = 0
    for t in r['trace']:
        z = t['choice']
        if z:
            speed = t['opening']['rise']/t['opening']['ratio']
            d,b = m.propose(z['h'],z['ratio'],speed,z['body'],o,u,v,r['material_prior'])
            assert abs(b-z['blend'])<1.e-9
            assert np.array_equal(o+u+d,np.array(t['issued'][1:4])/STEP)
            n += 1
        new = np.array(t['issued'][1:4])/STEP-o
        v,u = new-u,new
    return n


def compare(r,data,name,session):
    if data['active'] is None:
        assert session.drop(data)['state']=='inactive'
        return dict(seed=r['seed'],n=0)
    offered = [(t['obs']['now'],t) for t in r['trace'] if t['started']]
    start = offered[0][0]
    target = {round((when-start)*1000,3):t for when,t in offered if when-start<.6-1.e-8 and t['choice']}
    kw = {}
    if name in ('supplied','learn','home'):
        # All synthetic positions were exported relative to the nominal
        # pre-alignment Ready pose. This reference can be absent on hardware.
        data = dict(data,home=[0.]*5)
    if name=='supplied':
        kw['response'] = next(t['choice']['body'] for _,t in offered if t['choice'])
    if name not in ('home','fixed','frozen'):
        session.delay = r['delay_ms']*.001
    result = session.drop(data,**kw)
    proposals = {round(p['ms'],3):p for p in result['proposals']}
    available = sorted(set(target)&set(proposals))
    errors = [np.subtract(proposals[k]['issued'],proposals[k]['delta']) for k in available]
    return dict(seed=r['seed'],n=len(target),available=len(available),
                extra=len(set(proposals)-set(target)),errors=np.abs(errors).tolist(),
                ratio_error=abs(result['prior']-r['material_prior']),
                timing=[abs(proposals[k]['h']-target[k]['choice']['h'])*1000/30 for k in available],
                body_error=float(np.mean(abs(np.array(result['body'])-offered[0][1]['choice']['body']))))


def summarize(rows):
    items = [r for r in rows if r['n']]
    err = np.array([e for r in items for e in r['errors']])
    return dict(active=len(items),n=sum(r['n'] for r in items),available=len(err),extra=sum(r['extra'] for r in items),
                matches=int(np.sum(np.max(err,1)==0)),mae=float(err.mean()),timing=float(np.mean(
                    [v for r in items for v in r['timing']])),body=float(np.mean([r['body_error'] for r in items])),
                ratio=float(np.mean([r['ratio_error'] for r in items])))


def main():
    t = process_time()
    files = {Path(__file__),Path(motor.__file__),ROOT/'PROTOCOL.md',motor.POLICY,motor.base.MODEL,
             Path(export.__file__),Path(export.source.__file__),Path(export.source.source.__file__),
             Path(motor.base.__file__),Path(motor.arm.__file__),motor.arm.PRIOR}
    src = motor.ROOT/'results.json'
    files.update([src,*map(Path,json.loads(src.read_text())['pins'])])
    rows = {k:[] for k in MODES}
    count = 0
    for g in range(4):
        path = motor.ROOT/'carry'/f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            raw = json.load(f)
        sessions = {k:motor.Replay(learn_body=k!='frozen') for k in MODES}
        for r in raw[:8]:
            count += snapshot(sessions['fixed'].motor,r)
            data = export.convert(r)
            for k,session in sessions.items():
                rows[k].append(compare(r,data,k,session))
    stats = {k:summarize(v) for k,v in rows.items()}
    for k,s in stats.items():
        print(k,s)
    d = dict(stats=stats,snapshot=count,rows=rows,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    print(count,d['cpu'])
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
