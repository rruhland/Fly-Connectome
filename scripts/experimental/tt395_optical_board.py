"""Learn the camera's paddle-center and orientation coordinates from public encoders."""
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation

from . import tt302_original_stereo_replay as capture, tt381_joint_height_opponent as law
from .tt18_view import ImageColors
from .tt19_view import RIM_HUES, _blob, _rgb_rim
from .tt19_view_full_game import digest_json
from .tt19_view_trial import _paint
from .tt20_fixture import TT20Arena
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt395_relative_policy')
MAP = ROOT / 'body-map.npz'
SOURCE = Path('artifacts/tt371_long_ordinary/live.json.gz')
# Rosette calibration views only, all from past practice, chosen before trying RGB.
# Mechanical changes or validation access are forbidden.
FOLDS = (7428, 14900, 12724, 10852, 6404, 4196, 4772, 5860)
FIT_STEP = 6
HOLD = frozenset((12724, 5860))
MODEL_CLASS = (1, 2, 3)


def optical_fixture(original):
    def document(a):
        doc = original(a)
        asset, world = doc.find('asset'), doc.find('worldbody')
        body = next(b for b in world.iter('body')
                    if b.find("geom[@name='learner_racket']") is not None)
        racket = body.find("geom[@name='learner_racket']")
        center = np.fromstring(racket.get('pos', '0 0 0'), sep=' ')
        orientation = Rotation.from_quat(np.roll(np.fromstring(racket.get('quat', '1 0 0 0'), sep=' '), -1))
        from .tt19_view import RIM
        for i, (position, hue) in enumerate(zip(RIM, RIM_HUES, strict=True)):
            _paint(asset, body, f'tt395_optical_{i}', center + orientation.apply(position), hue, .014)
        return doc
    return document


def pose(frames, cameras):
    colors = {k: ImageColors(frame) for k, frame in frames.items()}
    marks = {i: {k: m for k, c in colors.items()
                 if (m := _blob(c, h, minimum=83., area=2, span=16)) is not None}
             for i, h in enumerate(RIM_HUES)}
    fit = _rgb_rim(cameras, marks)
    return None if fit is None else np.r_[*fit]


def calibrate(peek=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    source = _read(SOURCE)
    lookup = {c['id']:(c,r) for c,r in zip(source['cards'],source['rows'],strict=True)}
    start = process_time()
    with (law.h.old.base.native.driver.enabled(),
          patch.object(TT20Arena, '_model_document', optical_fixture(TT20Arena._model_document)),
          capture.stock.centered(source['ready']),
          closing(capture.opponent.arena()) as arena):
        cam,rig,_,_,_=capture.stock.resources(arena)
        with closing(cam):
            for i in FOLDS:
                c,row=lookup[i];out=ROOT/f'optical-calibration-{i}.npz'
                if out.exists() and not peek:
                    continue
                arena.launch(row['shot'],card=c);arena.partner.reset(seed=c['seed'])
                ticks=[]; enc=[]; poses=[]; missed=0
                for t,u in enumerate(row['actions']):
                    if t%FIT_STEP==0:
                        frames=cam.capture(); y=pose(frames,rig.fixed)
                        if peek:
                            for side, f in frames.items():np.save(f'/tmp/tt395-marked-{side}.npy',f)
                            print(frames['left'].shape, 'public paddle-center and normal',y, flush=True)
                            return
                        if y is not None:
                            ticks.append(t);enc.append(arena.joints.copy());poses.append(y)
                        else:missed+=1
                    arena.exchange(u,capture.stock.FAR_COMMAND)
                physical=digest_json([arena.events,arena.point_placements(),capture.audit(arena.events,opening_side=1)])
                expected=digest_json([row['events'],row['placements'],row['score']])
                if physical!=expected:
                    raise ValueError(f'{i} calibration markers changed actual physical play')
                print(i,'optical fits',len(ticks),'missing',missed,'CPU',round(process_time()-start,2),flush=True)
                np.savez_compressed(out,ticks=ticks,q=enc,pose=poses,missing=missed,physical=physical,expected=expected)


def polynomial(x,degree):
    x=np.atleast_2d(x)
    features=[np.ones(len(x)),*x.T]
    for k in range(2,degree+1):
        from itertools import combinations_with_replacement
        features += [np.prod(x[:,cols],axis=1) for cols in combinations_with_replacement(range(x.shape[1]),k)]
    return np.column_stack(features)


class BodyMap:
    def __init__(self,model=MAP):
        if isinstance(model,Path):
            with np.load(model) as a: model=dict(a)
        self.model=model
        self.mean,self.scale=model['median'],model['scale']
        self.degree=int(model['degree']);self.w=model['w']

    def predict(self,q):
        x=np.clip((np.atleast_2d(q)[:,:5]-self.mean)/self.scale,-3.,3.)
        d=polynomial(x,self.degree)@self.w
        d[:,3:] /= np.maximum(1e-9,np.linalg.norm(d[:,3:],axis=1)[:,None])
        return d


def fit():
    tracks=[];pins={str(SOURCE):_hash(SOURCE),str(Path(__file__)):_hash(Path(__file__))}
    for i in FOLDS:
        p=ROOT/f'optical-calibration-{i}.npz';pins[str(p)]=_hash(p)
        with np.load(p) as d:
            if d['physical']!=d['expected']:
                raise ValueError('Missing exact physical calibration audit')
            tracks.append((i,d['q'],d['pose']))
    train=np.concatenate([q for i,q,y in tracks if i not in HOLD]);y=np.concatenate([y for i,q,y in tracks if i not in HOLD])
    med=np.median(train[:,:5],axis=0); scale=np.maximum(.18,np.std(train[:,:5],axis=0))
    results=[]; chosen=None
    def weights(qq,yy,degree):
        m=polynomial(np.clip((qq[:,:5]-med)/scale,-3.,3.),degree)
        return solve(m.T@m+1e-4*len(m)*np.eye(m.shape[1]),m.T@yy,assume_a='pos')
    for degree in MODEL_CLASS:
        mm=dict(median=med,scale=scale,degree=degree,w=weights(train,y,degree))
        model=BodyMap(mm); e=[];a=[]
        for i,q,t in tracks:
            if i not in HOLD:continue
            z=model.predict(q);e.extend(np.linalg.norm(t[:,:3]-z[:,:3],axis=1));a.extend(np.rad2deg(np.arccos(np.clip((z[:,3:]*t[:,3:]).sum(axis=1),-1.,1.))))
        candidate=dict(degree=degree,center_mm=np.quantile(e,[.5,.9,.95]).tolist(),normal_deg=np.quantile(a,[.5,.9,.95]).tolist())
        candidate['center_mm']=[v*1000 for v in candidate['center_mm']]
        results.append(candidate)
    chosen=min(results,key=lambda x:x['center_mm'][1]+1.4*x['normal_deg'][1])
    q=np.concatenate([q for i,q,y in tracks]); y=np.concatenate([y for i,q,y in tracks])
    np.savez_compressed(MAP,median=med,scale=scale,degree=chosen['degree'],w=weights(q,y,chosen['degree']))
    _write(ROOT/'body-map.json',dict(pins=pins,calibration_releases=FOLDS,independent_optical_fit_validation=sorted(HOLD),
           model_sha256=_hash(MAP),labels='Stereo triangulation of four known passive paddle rim spots; no dynamic model state read',
           exact_physical_event_parity=True, optical_labels_by_release={str(i):len(q) for i,q,y in tracks},
           chosen=chosen, validation=results))
    print('TT395 public body fit',len(q),chosen,flush=True)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='peek':calibrate(peek=True)
    else:
        calibrate();fit()
