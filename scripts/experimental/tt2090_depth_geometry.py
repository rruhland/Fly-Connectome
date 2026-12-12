"""Separate pose, timing and motor limitations on earlier and later deep alerts."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2084_deep_block as B
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2090_depth_geometry')
PLAN = ROOT/'protocol.json'
L,W,T,K,D,Z = B.L,B.W,B.T,B.K,B.D,B.Z
G = K.G
MODES = ['optical','clock','geometry','drive','ordinary']
SEED = 20901212


def design():
    ROOT.mkdir()
    prev = _read(B.PLAN)
    files = [Path(m.__file__) for m in (G,T.L,B,W.V.R,T.C.F.B)]+[Path(__file__),
        B.PLAN,B.DATA,B.ROOT/'summary.json',G.LIMITS,W.V.R.MODEL]
    _write(PLAN,dict(pins={**prev['pins'],**W.T.G.B.A.pins(files)},seed=SEED,modes=MODES,
        method='Match TT2032 practice noise at 96 trials per mode on all 15 earlier '
        'and six later TT2084 first-packet alerts. Compare TT2034 with only the '
        'clock replaced, clock and posture replaced using the 1.15 second teacher, '
        'a .53 second drive teacher, and the two-knot teacher. Keep the original '
        'wrist branch in geometric trials. Retest each best at 16 perturbations. '
        'Teacher-only diagnostic. Count solutions missed by all 61 earlier options '
        'on the later six. Do not use later labels to practice a deployed policy.',
        gate='Favor geometric correction if it adds at least two solutions on six '
        'over optical and at least ties optical on 15. Seek at least two of three '
        'uncovered solutions by any teacher.'))


def fit(arm,limits,bank,r,p,w,sec):
    b = p['placements']['delivered'][r['leg']]['near_bounce']
    sep = next(e for e in p['events'] if e['time']>=b['time'] and
               e.get('collider')=='table' and e['kind']=='separation')
    with patch.object(G,'aim',lambda x,v:G.unit(T.L.outgoing(x,sec)-v)):
        info,d = G.fit(arm,limits,bank,w['ticks'][0],sep,sep['time']-w['t']/60)
    return dict(q=d['q'][0].tolist(),eta=float(d['ticks'][0]),count=info['slew'],
        angle=float(d['angle'][0]),radius=float(d['radius'][0]))


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    earlier,later = B.samples(m)
    optics = Z.E.bank()[2]
    arm = W.V.R.Arm()
    bank = G.sample(arm,m.limits)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for j,(i,(r,p,w,c,latch)) in enumerate(earlier+later):
            if j%3!=slot:
                continue
            t = w['ticks'][0]
            pose,eta = K.predict(t['x'],optics)
            lob,drive = [fit(arm,m.limits,bank,r,p,w,sec) for sec in (1.15,.53)]
            rng = np.random.default_rng([SEED,j])
            noise = rng.normal(size=(4,24,10))
            check = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
            row = dict(j=j,i=i,launch=r['launch'],prefix=r['prefix'],lob=lob,fast=drive,
                camera=dict(q=pose.tolist(),eta=eta),x=t['x'],key=W.key([t],None,0).tolist())
            for mode,base in zip(MODES,[row['camera'],dict(q=pose,eta=lob['eta']),lob,drive,None],strict=True):
                def score(z):
                    if base is None:
                        u = T.C.F.B.motion(t['x'],t['ref'],m.limits,arm.coef,z)
                    else:
                        u = T.motion(t['ref'],m.limits,base['q'],base['eta'],z)
                    return D.score(a,sim,c,latch,u)
                row[mode] = T.practice(score,noise,check)
            rows.append(row)
            print(j,row['launch'],[row[k]['stable'] if row[k]['paid'] else '-' for k in MODES],flush=True)
    _write(ROOT/f'part-{slot}.json',dict(plan=_hash(PLAN),rows=rows))


def report():
    paths = [ROOT/f'part-{i}.json' for i in range(3)]
    parts = list(map(_read,paths))
    assert all(p['plan']==_hash(PLAN) for p in parts)
    rows = sorted([r for p in parts for r in p['rows']],key=lambda r:r['j'])
    with np.load(B.DATA) as f,np.load(Z.ROOT/'paired.npz') as b:
        assert [r['launch'] for r in rows]==np.r_[f['launches0'],f['launches1']].tolist()
        missing = ~b['legal'][f['indices1']].astype(bool).any(1)
    def stats(group):
        return {mode:dict(legal=sum(r[mode]['paid'] for r in group),
            robust=sum(r[mode]['paid'] and r[mode]['stable']>=12 for r in group))
            for mode in MODES}
    prior,test = stats(rows[:15]),stats(rows[15:])
    gaps = [r for r,v in zip(rows[15:],missing,strict=True) if v]
    solved = [r['launch'] for r in gaps if any(r[k]['paid'] for k in MODES)]
    better = [k for k in MODES[1:4] if test[k]['legal']>=test['optical']['legal']+2 and
              prior[k]['legal']>=prior['optical']['legal']]
    return dict(pins=W.T.G.B.A.pins(paths+[PLAN]),prior=prior,test=test,gaps=stats(gaps),
        solved=solved,better=better,rows=rows)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print({k:v for k,v in s.items() if k not in ('rows','pins')})
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
