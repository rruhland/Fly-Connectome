"""Compare synthetic translations of archived observations to translated stereo renders."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1041_movement_yield as T, tt895_right_rehearsal as R
from .tt4_transfer_trial import _hash,_read,_write

P=T.P
ROOT=Path('artifacts/tt1042_rendered_shifts')
PLAN=ROOT/'protocol.json'
PUBLIC=ROOT/'observations.npz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    sources=[]
    for job in _read(P.PLAN)['jobs']:
        pt=_read(Path(job['file']))['points'][job['point']]
        for k in job['legs']:
            sources.append(dict(i=len(sources),file=job['file'],point=job['point'],k=k,t=pt['windows'][k]['t']))
    jobs=sorted(sources,key=lambda j:j['t'])[:12]
    files=[Path(__file__),Path(T.__file__),Path(P.__file__),Path(R.__file__),Path(R.W.A.roi.__file__),
           Path(R.W.A.roi.ROI.__file__),Path(R.W.A.roi.V.__file__),R.W.A.roi.V.CAM_CHECKPOINT,
           T.PLAN,P.PLAN,P.OBS,*(Path(j['file']) for j in jobs)]
    _write(PLAN,dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files},
        jobs=jobs,shifts=_read(T.PLAN)['test'],
        method='Twelve shortest TT957 unusual archived prefixes. Reissue every action '
        'and obtain exact original camera packets via normal RGB tracker. Fork eight '
        'trackers two control ticks after partner contact. Translate only the ball '
        'in each rendered stereo view by one constant amount through the fixed +6 '
        'decision time, restoring actual geometry before every court step. Evaluate '
        'a shortcut that simply adds the same horizontal offset to the original '
        'public optical position. Preserve original control timing and encoder '
        'history here. No learner feedback, phase realignment or game score.',
        gate='Require all unshifted estimates through +6 exact. Treat additive '
        'shifts as locally reliable at the same physical decision time only if '
        '90% of all 96 altered +6 projections match the rerendered projection '
        'within 0.4 control intervals, 20 mm in width AND 20 mm in height.'))


def render(a,wide,rig,job,shifts):
    pt=_read(Path(job['file']))['points'][job['point']]
    k=job['k']
    w=pt['windows'][k]
    onset=w['t']
    start=pt['placements']['delivered'][k]['far_contact']['step']+2
    assert onset==job['t'] and start<onset
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye=R.W.A.roi.observer(rig,a.control_dt,False,wide)
    contexts=[]
    shifted=np.full((len(shifts),7,6),np.nan)
    for t in range(onset+7):
        if t==start:
            contexts=[R.clone(eye,wide,rig) for _ in shifts]
        q=a.joints.copy()
        pos=a.ball.copy()
        for i,clone in enumerate(contexts):
            try:
                a.ball[:2]=pos[:2]+shifts[i]
                _,x,_,_,_=clone.step(t,wide,q)
                if t>=onset and x is not None:
                    shifted[i,t-onset]=x
            finally:
                a.ball[:]=pos
        _,x,_,_,_=eye.step(t,wide,q)
        if t>=onset:
            v=w['ticks'][t-onset]
            assert v['q']==q.tolist() and (x.tolist() if x is not None else None)==v['x']
        if t<onset+6:
            end,cap,_=P.H.A.O.advance(a,np.array(pt['actions'][t]))
            assert not end and not cap
    return shifted,[eye.camera.count['scheduled_stereo'],
                    sum(x.camera.count['scheduled_stereo'] for x in contexts)-len(shifts)*((start+1)//2)]


def compare(original,shifts,actual):
    synth=np.repeat(original[:,None],len(shifts),axis=1)
    synth[:,:,:,:2]+=shifts[None,:,None,:]
    def projection(x):
        y=T.Flight.view(x) if np.isfinite(x).all() else None
        return y[:3] if y is not None else np.full(3,np.nan)
    def report(j):
        x,y=(z[:,:,j].reshape(-1,6) for z in (synth,actual))
        delta=np.abs(y-x)
        error=np.abs(np.array(list(map(projection,x)))-np.array(list(map(projection,y))))
        valid=np.isfinite(error).all(1)
        good=(error<=[.4,.02,.02]).all(1)
        return dict(valid=int(valid.sum()),good=int(good.sum()),n=len(x),
                optical=np.nanpercentile(delta,[50,90,100],axis=0).tolist(),
                projected=np.nanpercentile(error,[50,90,100],axis=0).tolist())
    return {str(t):report(t) for t in (0,3,6)}


def run():
    p=_read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    shifts=np.array(p['shifts'])
    P.H.S.C.worker([4])
    a,(wide,rig,*_)=P.H.S.M.WORLD[0]
    a.max_steps=1000000
    ids=np.array([j['i'] for j in p['jobs']])
    with np.load(P.OBS) as archive:
        original=archive['observations'][ids,1:8,:6]
    start=process_time()
    altered,frames=[],[]
    for j in p['jobs']:
        with P.H.U.Y.course(a),P.H.S.C.NEAR.local.partner.enabled([]):
            translated,n=render(a,wide,rig,j,shifts)
            altered.append(translated)
            frames.append(n)
            print(j['i'],n,round(process_time()-start,1),flush=True)
    altered=np.stack(altered)
    result=compare(original,shifts,altered)
    np.savez_compressed(PUBLIC,original=original,shifted=altered,ids=ids,xy=shifts)
    s=dict(protocol=_hash(PLAN),observations=_hash(PUBLIC),stats=result,
           stereo=np.sum(frames,axis=0).tolist(),cpu=process_time()-start,
           advance=result['6']['good']>=.90*result['6']['n'])
    _write(ROOT/'summary.json',s)
    print(s['stats']['6'],s['advance'])


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
