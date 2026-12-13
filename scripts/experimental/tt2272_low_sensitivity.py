"""Can the earlier library withstand a millimetre on live rapid flights?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2264_response_bank as B, tt2213_contact_tolerance as U
from . import tt2230_postbounce_authority as A
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2272_low_sensitivity')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'sensitivity.npz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not DATA.exists()
    files = [Path(m.__file__) for m in (B,U,A,B.D,B.P,B.L)]
    files += [Path(__file__),B.PLAN,B.DATA,B.RESULT,B.ROOT/'summary.json',
              B.J.ROOT/'summary.json',B.F.BANK,U.PLAN,A.PLAN]
    _write(PLAN,dict(pins=B.F.W.T.G.B.A.pins(files),method='TT2264 historical cuts. '
        'Compare each actual command tape and every nominal legal alternative from '
        'the 66 earlier options. Exclude 14180 leg 2, which starts after bounce. '
        ' Reissue nominal and both signs of 1 mm incoming '
        'height shift at onset, then the same two shifts after table separation '
        'during ascent above .84 m. Verify unshifted native exits. No motion '
        'changes, privileged policy inputs, altered clock or game scores. '
        'Report survival of actual legal shots and best possible coverage among '
        'the recorded options. Do not pool across groups.',
        gate='Inspect whether even best-case coverage survives on at least half '
        'of the pre-bounce large drops and whether more shots survive perturbations '
        'after the table than before.'))


def run(slot):
    design()
    a,m,sim = B.L.setup(int(slot))
    coach = B.E.bank()
    with np.load(B.F.BANK) as f,np.load(B.RESULT) as y:
        bank,base = dict(f),dict(y)
    rows = []
    with B.study(),B.P.T.course(a),B.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(B.D.load(m,0)):
            t = w['ticks'][0]
            start = pt['placements']['delivered'][r['leg']]['near_bounce']['step']
            if w['t']>=start:
                assert (r['launch'],r['leg'])==(14180,2)
                continue
            u = np.concatenate([B.D.tape(pt,w['t'])[None],B.E.motions(t,m.limits,coach),
                                B.shifts(t,m.limits,bank)])
            idx = np.unique(np.r_[0,np.flatnonzero(base['legal'][i])])
            u = u[idx]
            post = np.repeat(u,3,axis=0)
            shifts = np.tile(np.array([[0.,0,0],[0.,0,-.001],[0.,0,.001]]),(len(idx),1))
            z,mark = U.probe(a,sim,c,latch,post,shifts)
            for key in ('legal','exit','approach'):
                np.testing.assert_allclose(z[key][::3],base[key][i,idx],atol=1.e-10)
            before = [B.D.score(a,sim,A.shifted(a,c,dz),latch,u)['legal'] for dz in (-.001,.001)]
            record = np.full((67,5),-1,dtype=np.int8)
            record[idx] = np.column_stack([z['legal'].reshape(-1,3),*before])
            rows.append(record)
    np.savez_compressed(DATA,results=rows)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)


def report():
    rows = _read(B.J.ROOT/'summary.json')['rows']
    with np.load(DATA) as f,np.load(B.RESULT) as z:
        d = f['results']
        keep = [r['lead']>0 for r in rows]
        valid = z['legal'][keep].astype(bool)
    rows = [r for r in rows if r['lead']>0]
    np.testing.assert_array_equal(valid,d[:,:,0]>0)
    valid[:,0] = True
    np.testing.assert_array_equal(d>=0,np.broadcast_to(valid[:,:,None],d.shape))
    won = d[:,:,0]>0
    early = won&(d[:,:,3:]>0).all(2)
    late = won&(d[:,:,1:3]>0).all(2)
    def stats(mask):
        def count(y):
            return dict(live=int(y[mask,0].sum()),covered=int(y[mask].any(1).sum()),
                        options=int(y[mask,1:].sum()))
        return dict(n=int(mask.sum()),nominal=count(won),early=count(early),late=count(late),
                    all_four=count(early&late))
    drop = np.array([r['drop']>=1. for r in rows])
    deep = np.array([r['v']['depth']>=1.10 for r in rows])
    low = np.array([r['optical_height']<=1.04 for r in rows])
    return dict(plan=_hash(PLAN),data=_hash(DATA),all=stats(np.ones(len(rows),bool)),drop=stats(drop),
                deep=stats(deep),low=stats(low),high=stats(~low))


if __name__=='__main__':
    run(sys.argv[1])
