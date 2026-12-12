"""Pre-contact prediction of lateral and depth misses across ordinary and specialized drives."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt936_lateral_options as K,tt888_direct_credit as D
from .tt4_transfer_trial import _read,_write,_hash

G = K.G
ROOT = Path('artifacts/tt941_exit_prediction')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(K.PLAN)
    pins = p['pins']
    files = [Path(__file__),K.PLAN,K.ROOT/'summary.json',Path(D.H.B.H.C.__file__),Path(D.H.B.__file__)]
    for job,h in zip(p['jobs'],_read(K.ROOT/'summary.json')['files'],strict=True):
        f = K.path(job['i'],job['j'])
        assert _hash(f)==h
        files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=p['jobs'],
        method='At +7 and +10 of each matched TT936 opportunity reconstruct '
        'the current drive on the public camera and encoder trace. '
        'Check command identity through each cue. Predict first outgoing '
        'velocity with the original contact model, project width using '
        'TT888 horizontal range contraction, depth with TT888. Warn '
        'for projected width beyond 0.7625 m, depth beyond 1.37 m '
        'or departure toward the player. No true separation in the '
        'estimate. Historical diagnosis after examining actual misses.',
        gate='Require warnings on >=4/6 misses with <=2/14 wins and '
        '>=2/3 right outside misses correctly indicated lateral. '
        'Otherwise reject raw trim triggers and investigate the model.'))


def prediction(m,x,q,prev,ref,d):
    _,_,path = m.predict(x,q,prev,ref,d)
    z = D.H.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    flight = D.H.B.estimate(x,z)[0]
    t = z[0]
    height = x[2]+x[5]*t-4.905*t*t
    vx,vy,vz = z[18:21]
    dt = (vz+np.sqrt(max(0.,vz*vz+19.62*(height-.78))))/9.81
    lateral = x[0]+x[3]*t+vx*dt/(1.+.055*max(0.,vy*dt))
    return dict(width=float(lateral),depth=flight,departure=z[18:21].tolist(),
                lateral=bool(abs(lateral)>.7625),alert=bool(abs(lateral)>.7625 or flight>1.37 or vy<0.))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t0 = process_time()
    m = G.motor('combined')
    rows = []
    for job in p['jobs']:
        g = _read(Path(job['f']))
        pt = g['points'][job['j']]
        for z in _read(K.path(job['i'],job['j']))['rows']:
            c = z['case']
            if not all(u['arrival']==c['arrival'] for u in z['records']):
                continue
            k = c['leg']
            w = pt['windows'][k]
            mem = G.Memory('carry',g['start'])
            for old in g['points'][:job['j']]+[pt]:
                for v in (old['credit'][:k] if old is pt else old['credit']):
                    mem.update(v['eligibility'],v['legal'])
            move = G.Select(m,mem)
            prev = np.array(w['pre'][-1]['q'])
            pred = []
            for j,v in enumerate(w['ticks'][:11]):
                q,x,ref = np.array(v['q']),v['x'],np.array(v['ref'])
                u = move.step(j,x,q,prev,ref,m.limits)
                assert u.tolist()==pt['actions'][c['t']+j]
                if j in (7,10):
                    d = move.block if c['key']=='route' and c['use'] else move.d[j:]
                    assert len(d)>=10 and not move.slow and x[4]<-.85
                    pred.append(prediction(m,x,q,prev,ref,d[:10]))
                prev = q
            rows.append(dict(i=job['i'],point=job['j'],leg=k,paid=c['paid'],skill=c['key'],pred=pred))
            print(job['i'],k,c['paid'],[(round(v['width'],2),round(v['depth'],2)) for v in pred])
    assert len(rows)==20 and sum(r['paid'] for r in rows)==14
    stats = []
    for ix in range(2):
        flags = [r for r in rows if r['pred'][ix]['alert']]
        outside = sum(r['pred'][ix]['lateral'] for r in rows if not r['paid'] and r['i'] in (17,19,23))
        lost = sum(r['paid'] for r in flags)
        stats.append(dict(faults=len(flags)-lost,wins=lost,outside=outside,
                     advance=len(flags)-lost>=4 and lost<=2 and outside>=2))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,rows=rows,cpu=process_time()-t0))


if __name__=='__main__':
    globals()[sys.argv[1]]()
