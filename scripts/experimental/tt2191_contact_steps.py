"""Trace every 480 Hz blade contact sample in the earlier delayed drill."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2161_face_audit as B
from .tt4_transfer_trial import _hash,_read,_write

C = B.C
P,R,L,V,W = C.P,C.R,C.L,C.V,C.W
ROOT = Path('artifacts/tt2191_contact_steps')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(C.__file__),Path(B.__file__),B.ROOT/'summary.json',C.PLAN]
    _write(PLAN,dict(pins={**_read(B.ROOT/'summary.json')['pins'],**W.T.G.B.A.pins(files)},
        method='Reissue TT2160 moves, including the original TT2133 practice and '
        'sensitivity probes. Recover first 10 substeps of blade contact with '
        'current ball state and measured collision normal, signed gap, radius '
        'and pre/post velocity. Verify earlier labels and material speeds. '
        'Classify transitions by crossing inside radius 76 mm before separation. '
        'Compare wins with failed front rim touches. Historical teacher only.'))


@lru_cache(maxsize=2)
def instrument(latch):
    base = V.C.B.inject
    def inject(src):
        code = base(src)
        marker = 'if (hit && !touching_blade) {'
        start = 'double best_approach ='
        assert code.count(marker)==code.count(start)==1
        return code.replace(start,'int samples = 0; '+start).replace(marker,'''
                    if (hit && traces) {
                        samples++;
                        // These precontact trace records have already been written.
                        if (samples <= 10 && t >= samples) {
                            double* slot = traces + (static_cast<size_t>(i)*frames + samples)*17;
                            const double* rot = d->geom_xmat + 9 * blade;
                            double normal[3] = {rot[2],rot[5],rot[8]};
                            if (normal[1]<0.) mju_scl3(normal,normal,-1.);
                            double offset[3], radial[3];
                            mju_sub3(offset,initial,d->geom_xpos + 3*blade);
                            mju_cross(radial,offset,normal);
                            slot[0] = d->time - start;
                            slot[1] = mju_norm3(radial);
                            slot[2] = mju_dot3(offset,normal);
                            std::copy_n(normal,3,slot+3);
                            const double* contact = blade_contact->frame;
                            mju_scl3(slot+6,contact,blade_contact->geom[0]==blade ? 1. : -1.);
                            std::copy_n(initial+3,3,slot+9);
                            std::copy_n(d->qvel+vel,3,slot+12);
                            slot[15] = blade_contact->dist;
                            slot[16] = samples;
                        }
                        traces[static_cast<size_t>(i)*frames*17+15] = samples;
                    }
                    '''+marker)
    with patch.object(V.C.B,'inject',inject):
        return C.instrument.__wrapped__(latch)


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    old = C.load()
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]),patch.object(V,'compiled',instrument):
        for i in range(slot,49,4):
            r,p,w,c,latch = (train+test)[i]
            t = w['ticks'][0]
            moves = P.motion(t,m.limits,old['q'][i],old['eta'][i],old['z'][i],C.A.J)
            s,tr = R.trial(a,sim,c,latch,moves)
            for k in ('approach','legal','exit'):
                np.testing.assert_allclose(s[k],old[k][i],atol=1.e-10)
            np.testing.assert_allclose(tr[:,0,:15],old['motion'][i],atol=1.e-10)
            count = np.where(s['approach'][:,18]>0,tr[:,0,15],0).astype(int)
            assert count.max()<=10
            hit = tr[:,1:11].copy()
            used = np.arange(10)<count[:,None]
            hit[~used] = 0
            np.testing.assert_array_equal(hit[:,:,16],used*(np.arange(10)+1))
            rows.append(hit)
            print(i,int(count.max()),flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,hits=rows)
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def load():
    x = np.zeros((49,113,10,17))
    for j in range(4):
        f = ROOT/f'part-{j}.npz'
        assert _read(f.with_suffix('.json'))==dict(plan=_hash(PLAN),data=_hash(f))
        with np.load(f) as d:
            x[j::4] = d['hits']
    return x


def report():
    d,x = C.load(),load()
    f = B.features(d['approach'],d['motion'])
    y = d['legal'].astype(bool)
    used = x[...,16]>0
    count = used.sum(-1)
    np.testing.assert_array_equal(count>0,~f['miss'])
    np.testing.assert_allclose(x[:,:,0,1][~f['miss']],f['radial'][~f['miss']],atol=1.e-10)
    np.testing.assert_allclose(x[:,:,0,9:12][~f['miss']],d['motion'][~f['miss'],3:6],atol=1.e-10)
    assert not np.any((x[...,1]>.076)&used&(x[...,2]>0)&(x[...,1]>.098))
    moved = ((x[...,1]<=.076)&(x[...,2]>0)&used).any(-1)
    rim = f['rim']&(f['height']>0)
    dy = x[...,13]-x[...,10]
    impulse = np.maximum(dy,0.).sum(-1)
    alignment = B.dot(x[...,3:6],x[...,6:9])
    def stats(mask):
        def median(v):
            return float(np.median(v[mask])) if mask.any() else None
        two = mask&(count>1)
        return dict(n=int(mask.sum()),won=int((y&mask).sum()),inward=int((moved&mask).sum()),
            samples=median(count),start_mm=median(x[:,:,0,1]*1000),end_mm=median(np.min(
                np.where(used,x[...,1],np.inf),axis=-1)*1000),
            swept_mm=float(np.median((x[:,:,0,1]-x[:,:,1,1])[two]*1000)) if two.any() else None,
            first_alignment=median(alignment[:,:,0]),best_alignment=median(alignment.max(-1)),
            first_fraction=median(dy[:,:,0]/np.maximum(impulse,1.e-8)))
    chosen = np.arange(113)==96
    # Remove carried elites and all repeated checks from proposal counts.
    unique = np.isin(np.arange(113),np.r_[0:24,29:48,53:72,77:96])
    cases = dict(selected=rim&chosen&y,face=f['face']&chosen&y,edge_wins=rim&unique&y,
        edge_faults=rim&unique&~y,cross=rim&unique&moved,stay=rim&unique&~moved)
    files = [PLAN]+[ROOT/f'part-{j}.{k}' for j in range(4) for k in ('npz','json')]
    return dict(pins=W.T.G.B.A.pins(files),groups={k:stats(m) for k,m in cases.items()})


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['groups'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
