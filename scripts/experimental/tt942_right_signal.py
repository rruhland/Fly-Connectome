"""Check the TT941 right directional signal on disjoint prior courses."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt941_exit_prediction as A,tt894_right_course as H
from .tt4_transfer_trial import _read,_write,_hash

K,G,R = A.K,A.G,H.R
ROOT = Path('artifacts/tt942_right_signal')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(A.__file__),A.PLAN,A.ROOT/'summary.json',H.PLAN,G.PLAN]
    jobs = []
    exclude = {pt['card']['id'] for j in _read(K.PLAN)['jobs'] for pt in _read(Path(j['f']))['points']}
    seen = set()
    for tag,src,ids in [('trio',H,range(12)),('combined',G,G.INDICES)]:
        for i in ids:
            f = src.ROOT/f'{tag}-{i:02}.json.gz'
            files.append(f)
            z = _read(f)
            pts = [z['point']] if tag=='trio' else z['points']
            for j,pt in enumerate(pts):
                assert pt['card']['id'] not in exclude|seen
                seen.add(pt['card']['id'])
                jobs.append(dict(tag=tag,f=str(f),i=i,j=j))
    pins = _read(A.PLAN)['pins']
    pins.update(_read(H.PLAN)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,
        method='TT941 raw depth and width trigger failed. Right '
        'outward width above +.7625 at +7 alone covered three right '
        'sideline misses with zero lost wins on TT934. Check that '
        'signal unchanged on all regular-speed right cues of TT894 '
        'trio and TT919 combined. Check active prefix and chosen drive. '
        'These archives predate TT934 and use different launches. No '
        'future outcomes in prediction. Count all excluded slow cues.',
        gate='Require >=3 faults flagged, at most one paid flag, at '
        'least one fault flag in each course. Otherwise reject transfer '
        'of raw forecast and learn calibration.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    m = G.motor('combined')
    rows = []
    slow = 0
    for job in p['jobs']:
        z = _read(Path(job['f']))
        pt = z['point'] if job['tag']=='trio' else z['points'][job['j']]
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            if not R.right(w['ticks'][0]['x']):
                continue
            e = c['eligibility']
            if e.get('slow'):
                slow += 1
                continue
            m.policy.active = bool((e.get('right') or {}).get('use'))
            prev = np.array(w['pre'][-1]['q'])
            for j,v in enumerate(w['ticks'][:8]):
                q,x,ref = np.array(v['q']),v['x'],np.array(v['ref'])
                if x is not None and x[4]<-.85:
                    d = m.policy.read(j,x)[0]
                u = m.actor.act('optical',d[j],q,prev,ref,m.limits)
                assert u.tolist()==pt['actions'][w['t']+j]
                if j==7:
                    assert x is not None and x[4]<-.85
                    v = A.prediction(m,x,q,prev,ref,d[j:j+10])
                    rows.append(dict(job=job,k=k,paid=c['legal'],pred=v,alert=v['width']>.7625))
                prev = q
    flags = [r for r in rows if r['alert']]
    fail = [r for r in flags if not r['paid']]
    ok = len(fail)>=3 and len(flags)-len(fail)<=1 and len({r['job']['tag'] for r in fail})==2
    print(len(rows),slow,sum(r['paid'] for r in rows),len(flags),len(fail),ok)
    for r in flags:
        print(r['job']['tag'],r['job']['i'],r['k'],round(r['pred']['width'],2),r['paid'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,slow=slow,advance=ok,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
