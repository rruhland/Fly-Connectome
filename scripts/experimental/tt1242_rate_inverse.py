"""Direct allocation of a requested paddle displacement in attainable joint rates."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from . import tt1241_early_center as live,tt653_body_feedback as body
from .tt4_transfer_trial import _hash, _read, _write

early,proof = live.early,live.proof
ROOT = Path('artifacts/tt1242_rate_inverse')
PLAN = ROOT/'protocol.json'


def design():
    p=_read(live.PLAN)
    src=live.ROOT/'summary.json'
    assert not _read(src)['advance']
    files=[Path(__file__),Path(live.__file__),Path(body.__file__),live.PLAN,src]
    files.extend(live.ROOT/f'case-{i:03}.json.gz' for i in p['selected'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _write(PLAN,dict(pins=p['pins'],selected=p['selected'],roles=['archive','early','drive','small','rate'],
        method='Same seven TT1241 alerts after seeing the small realized changes. Keep the '
        'current predicted path, requested translation, near-contact orientation and '
        'eligibility. Replace the closed-loop drive correction with a linear least-squares '
        'inverse on physical rates. Constrain all ten rates and cumulative actuator references. '
        'Convert the new rate sequence to feedback drives using the TT653 learned change in '
        'body state. Compare the 35 mm and original capped translations. Native replay with '
        'actual encoder feedback from the same prefix. Prior three roles carried from TT1241 '
        'after verifying archive and unaltered early commands. No action search during play.',
        gate='Preserve TT1241 requirement for two rapid rescues and one other rescue with no '
             'lost wins. Also count changes in absolute optical offset and actual touches.'))


def inverse(arm,m,path,d,prev,ref,t,direction,distance):
    """One linear inverse. The solver never calls an actor, simulator or outcome model."""
    stride,lo,hi=[np.asarray(a[:5]) for a in m.limits]
    ref=np.array(ref[:5])
    gain=m.actor.gain
    a,b=body.dynamics(arm.motion)
    impulse=[np.zeros((15,50))]
    rates,states,refs=[],[],[]
    for i,q in enumerate(path[:-1]):
        state=body.body(q,prev,ref)
        states.append(state)
        u=np.clip(d[i]-gain@state,-.8,.8)
        nxt=np.clip(ref+stride*u,lo,hi)
        rates.append((nxt-ref)/stride)
        refs.append(nxt)
        prev,ref=q,nxt
        op=a@impulse[-1]
        op[:,5*i:5*i+5]+=b*stride
        impulse.append(op)
    rates,states,refs=np.array(rates),np.array(states),np.array(refs)
    mat=[]
    for j in range(round(t)-1,round(t)+2):
        if 1<=j<=10:
            mat.append((arm.tangent(path[j])@impulse[j][:5])*np.repeat([1.,.18],3)[:,None])
    rhs=np.tile(np.r_[distance*direction,np.zeros(3)],len(mat))
    design=np.vstack(mat)
    cost=design.T@design+.003**2*np.eye(50)
    target=design.T@rhs
    running=np.kron(np.tril(np.ones((10,10))),np.diag(stride))
    bounds=LinearConstraint(running,(lo-refs).ravel(),(hi-refs).ravel())
    limits=np.column_stack((-.8-rates.ravel(),.8-rates.ravel()))
    # Roundoff at the reference bounds must leave the original movement feasible.
    limits[:,0]=np.minimum(limits[:,0],0.)
    limits[:,1]=np.maximum(limits[:,1],0.)
    fit=minimize(lambda x:float(500*x@cost@x-1000*target@x),np.zeros(50),
                 jac=lambda x:1000*(cost@x-target),method='SLSQP',constraints=bounds,bounds=limits,
                 options={'ftol':1.e-8,'maxiter':140})
    if not fit.success:
        raise ValueError(fit.message)
    delta=fit.x
    planned=rates+delta.reshape(10,5)
    assert np.max(abs(planned))<=.8000001
    goals=refs+np.cumsum(stride*delta.reshape(10,5),axis=0)
    assert np.all(goals<=hi+1.e-7) and np.all(goals>=lo-1.e-7)
    issued=planned+(states+np.array(impulse[:-1])@delta)@gain.T
    return issued,dict(rates=planned.tolist(),goals=goals.tolist(),target=rhs.tolist(),
                       expected=(design@delta).tolist())


def evaluate(motor,arm,s,r,i):
    pt=_read(Path(r['file']))['points'][r['point']]
    k,j=r['leg'],r['j']
    w=pt['windows'][k]
    ticks=w['ticks']
    m,d,_,_,distance=live.prepare(motor,arm,w,r,s)
    q,prev,ref=ticks[j]['q'],ticks[j-1]['q'],ticks[j]['ref']
    _,path,t,error,axes,_=early.forecast(arm,m,ticks[j]['x'],q,prev,ref)
    direction=error@axes/np.linalg.norm(error)
    state,c,original=live.setup(pt,k,j)
    first=_read(live.ROOT/f'case-{i:03}.json.gz')
    assert original==first['results'][0] and c==first['case'] and first['d']==d.tolist()
    commands,checks,results=[],[],[]
    for amount in (.035,distance):
        issued,note=inverse(arm,m,path,d,prev,ref,t,direction,amount)
        commands.append(issued.tolist())
        checks.append(note)
        results.append(live.trial(c,state,arm,m,ticks[j-1:j+1],issued))
    return dict(protocol=_hash(PLAN),i=i,case=c,commands=commands,checks=checks,results=results)


def run():
    p=_read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s=_read(early.ROOT/'summary.json')
    start=process_time()
    arm=early.P.model.Arm()
    m=early.control.N.T.motor('prior')
    live.S.C.worker([1])
    a=live.S.M.WORLD[0][0]
    a.max_steps=1000000
    rows=[]
    for i in p['selected']:
        r=s['rows'][i]
        file=ROOT/f'case-{i:03}.json.gz'
        if not file.exists():
            with proof.context(r['study'])(a), live.S.C.NEAR.local.partner.enabled([]):
                z=evaluate(m,arm,s,r,i)
            _write(file,z)
        z=_read(file)
        assert z['protocol']==_hash(PLAN) and z['i']==i
        first=_read(live.ROOT/f'case-{i:03}.json.gz')['results']
        data=[first[k] for k in (0,1,3)]+z['results']
        row=dict(i=i,study=r['study'],launch=r['launch'],digest=_hash(file),legal=[t['legal'] for t in data],
            touch=[t['hit'] is not None for t in data],
            error=[None if t.get('error') is None else float(np.linalg.norm(t['error'])) for t in data])
        rows.append(row)
        print(row,process_time()-start,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run}[step]()
