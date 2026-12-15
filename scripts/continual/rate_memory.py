"""CL041. Learn joint response on the original action and predict another."""
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import authority_score as audit
from .authority import DATA, pitch, read, digest

ROOT = Path('artifacts/cl041_rate_memory')
PLAN = ROOT/'PROTOCOL.md'
RATES = np.arange(1,8)*.01
ROLES = ('carry','frozen','reset','wins','faults','global','constant','reference')


def simulate(q,ref,commands,limits):
    """Compute reference trajectories from pre-action information."""
    steps,low,high = limits
    targets = ref+np.cumsum(steps*commands,axis=1)
    assert (targets>=low-1.e-9).all() and (targets<=high+1.e-9).all()
    state = np.broadcast_to(q,(len(commands),len(RATES),5)).copy()
    trajectory = []
    for goal in targets.transpose(1,0,2):
        state += np.clip(goal[:,None,:]-state,-RATES[:,None],RATES[:,None])
        trajectory.append(state.copy())
    return np.stack(trajectory),targets


def select(key,keys,loss,role):
    if role=='constant' or not len(keys):
        return np.full(5,3)
    if role!='global':
        neighbors = np.argsort(np.square(keys-key).sum(1),kind='stable')[:12]
        loss = loss[neighbors]
    return loss.mean(0).argmin(0)


def readout(keys,loss,win,train,test,role):
    """Use only earlier tracking errors for each new decision."""
    def admit(i):
        return (role!='wins' or win[i]) and (role!='faults' or not win[i])
    memory = [i for i in train if admit(i)]
    def pick(i):
        return select(keys[i],keys[memory],loss[memory],role)
    before = np.stack([pick(i) for i in train])
    if role=='reset':
        memory.clear()
    out = []
    for i in test:
        out.append(pick(i))
        if role not in ('frozen','constant','reference') and admit(i):
            memory.append(i)
    after = np.stack([pick(i) for i in train])
    return before,np.stack(out),after


def height(arm,pose):
    z = arm.pose(pose.reshape(-1,5))[:,2].reshape(-1,2)
    return 1000*(z[:,1]-z[:,0])


def predict(arm,final,ref,caps,role):
    if role=='reference':
        pose = ref
    else:
        idx = np.broadcast_to(caps[:,None,None,:],(*final.shape[:2],1,5))
        pose = np.take_along_axis(final,idx,axis=2)[:,:,0]
    return height(arm,pose)


def metrics(pred,actual):
    error = abs(pred-actual)
    return dict(mae=float(error.mean()),first5=float(error[:5].mean()),
                sign_errors=int(((pred<0)!=(actual<0)).sum()),
                reversals=int((pred<0).sum()),detected=int(((pred<0)&(actual<0)).sum()))


def report():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    arm = Arm()
    assert audit.report()==read(audit.ROOT/'results.json')
    with np.load(DATA) as src,np.load(pitch.ROOT/'trial.npz') as p:
        d,keys = dict(src),p['key']
    rows = read(pitch.BASE.ROOT/'cases.json')['rows']
    ids = d['index']
    train = np.flatnonzero(ids>=61)
    test = np.flatnonzero(ids<61)
    launches = np.array([rows[i]['launch'] for i in ids[test]])
    assert not set(launches)&{rows[i]['launch'] for i in ids[train]}
    k,actual,_,ok = audit.sample(d)
    assert ok.all()
    records = []
    for i,t in enumerate(k):
        state,ref = simulate(d['q0'][i],d['ref0'][i],d['commands'][i,:2,:t],d['limits'][i])
        np.testing.assert_allclose(ref,d['reference'][i,:2,:t],atol=1.e-10)
        # Only the played baseline's encoder sequence can update the learner.
        error = abs(state[:,0]-d['encoder'][i,0,:t,None,:]).mean(0)
        records.append((state[-1],ref[:,-1],error))
    final,refs,loss = map(np.stack,zip(*records))
    truth = height(arm,actual[:,:2])
    results = {}
    for role in ROLES:
        first,caps,last = readout(keys,loss,d['win'][:,0],train,test,role)
        def assess(index,rates):
            return predict(arm,final[index],refs[index],rates,role)
        pred = assess(test,caps)
        error = abs(pred-truth[test])
        results[role] = dict(rapid=metrics(pred,truth[test]),before=metrics(assess(train,first),truth[train]),
                              after=metrics(assess(train,last),truth[train]),pred=pred.tolist(),
                              rates=RATES[caps].tolist() if role!='reference' else None,
                              by_launch={str(j):float(error[launches==j].mean()) for j in np.unique(launches)})
    carry = results['carry']
    err = abs(np.array(carry['pred'])-truth[test])
    compare = {}
    for role in ROLES[1:]:
        diff = abs(np.array(results[role]['pred'])-truth[test])-err
        best = max(np.unique(launches),key=lambda j:diff[launches==j].sum())
        compare[role] = dict(removed=int(best),remaining=float(diff[launches!=best].mean()))
    mae = carry['rapid']['mae']
    passed = (all(mae<=.9*results[r]['rapid']['mae'] for r in ('frozen','reset','constant','reference'))
              and all(mae<results[r]['rapid']['mae'] for r in ('wins','faults','global'))
              and all(compare[r]['remaining']>0 for r in ('frozen','reset'))
              and carry['after']['mae']<=1.05*carry['before']['mae'])
    return dict(methods=results,advance=passed,compare=compare,actual=truth[test].tolist(),
                launches=launches.tolist(),index=ids[test].tolist(),
                pins={str(p):digest(p) for p in (PLAN,Path(__file__),DATA,audit.ROOT/'results.json')})


if __name__=='__main__':
    start = process_time()
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(process_time()-start,out['advance'],out['compare'])
    for role,d in out['methods'].items():
        print(role,d['rapid'],d['before']['mae'],d['after']['mae'])
