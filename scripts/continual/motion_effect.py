"""CL206. Match pre-existing forked commands to the same sensor prefix."""
from pathlib import Path
from time import process_time
import numpy as np
from . import diverse_practice as practice,encoder_trials as pulse,center_control_trials as center
from .motion_steps_score import skill,digest,_read,_write
from .impact_contrast import norm

ROOT = Path('artifacts/cl206_motion_effect')
LEAD = pulse.LEAD


def archive(mod,files):
    path = mod.ROOT/'checks.json'
    assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    files.update([path,mod.DATA,Path(mod.__file__)])
    with np.load(mod.DATA) as z:
        return dict(z)


def rollout(models,prev,q,before,ref,u,limits):
    """All alternatives start from identical encoder and reference pairs."""
    n,m,t,j = u.shape
    stride,lo,hi = limits[:,:5]
    def repeat(a):
        return np.repeat(a,m,axis=0)
    path = [repeat(before),repeat(ref)]
    for step in u.reshape(-1,t,j).transpose(1,0,2):
        path.append(np.clip(path[-1]+stride*step,lo,hi))
    path = np.stack(path,axis=1)
    def predict(model):
        y = skill.rollout(model,repeat(prev),repeat(q),path)
        return np.concatenate((repeat(q)[:,None],y),axis=1).reshape(n,m,t+1,j)
    return {k:predict(v) for k,v in models.items()}


def auc(y,score):
    i,j = score[y>=.003],score[y<.0001]
    if not len(i)*len(j):
        return None
    return float(((i[:,None]>j)+.5*(i[:,None]==j)).mean())


def check_probes(motion,record):
    command = record['training_commands']
    actual = record['training_q']
    baseline = actual[:,:1]
    valid = np.isfinite(actual).all((2,3))&np.isfinite(baseline).all((2,3))
    active = (abs(command-command[:,:1])>1.e-10).any((2,3))
    joint = np.abs(command-command[:,:1]).max(2).argmax(2)
    def diff(q):
        return abs(q-q[:,:1]).max((2,3))
    def measure(mask):
        take = mask&valid
        a = diff(actual)[take]
        def score(p):
            return dict(auc=auc(a,p),mae=float(abs(p-a).mean()),med=float(np.median(p)))
        return dict(n=len(a),missing=int((mask&~valid).sum()),null=int((a<.0001).sum()),
                    active=int((a>=.003).sum()),zero=score(np.zeros_like(a)),
                    **{k:score(diff(v[:,:,-2:])[take]) for k,v in motion.items()})
    return [measure(active)]+[measure(active&(joint==i)) for i in range(3)]


def metrics(truth,preds):
    def delta(v):
        return v[:,1]-v[:,0]
    target = delta(truth)
    def score(pred):
        err = norm(pred-target)
        return dict(mean=float(err.mean()),median=float(np.median(err)),p90=float(np.quantile(err,.90)),
                    cosine=float((target*pred).sum()/max(1.e-12,np.linalg.norm(target)*np.linalg.norm(pred))))
    return dict(zero=score(np.zeros_like(target)),**{k:score(delta(v)) for k,v in preds.items()})


def sample(path,t):
    """Linear position and local interval slope, evaluation only."""
    assert np.min(t)>=0 and np.max(t)<=path.shape[2]-1
    i,j = np.indices(t.shape)
    k = np.minimum(np.floor(t).astype(int),path.shape[2]-2)
    start = path[i,j,k]
    step = path[i,j,k+1]-start
    pose = start+(t-k)[...,None]*step
    n = pose[...,3:]
    n /= norm(n)[...,None]
    return dict(center=pose[...,:3],face=n,speed=60*step[...,:3])


def grade(arm,motion,u,approach,pre,pad,j):
    hit = approach[...,18]==1
    time = (60*approach[...,0]-.125-(LEAD-pad+j)[:,None]).round(5)
    loc = np.arange(u.shape[2])[None,None,:]
    changed = (abs(u-u[:,:1])>1.e-10).any(3)
    altered = (changed&(loc<np.minimum(time,time[:,:1])[...,None])).any(2)
    pairs = hit&hit[:,:1]&altered
    i,k = np.where(pairs)
    pick = np.column_stack((np.zeros_like(k),k))
    def select(a):
        return a[i[:,None],pick]
    t = select(time)
    truth = dict(center=select(approach[...,4:7]),face=select(approach[...,7:10]),
                 speed=select(pre[...,12:15]))
    paths = {key:arm.pose(select(v).reshape(-1,5)).reshape(len(i),2,v.shape[2],6)
             for key,v in motion.items()}
    def compare(h):
        readings = {key:sample(v,h) for key,v in paths.items()}
        return {key:metrics(a,{k:v[key] for k,v in readings.items()}) for key,a in truth.items()}
    return dict(n=len(i),inputs=len(np.unique(i)),both=int((hit&hit[:,:1]).sum()-hit[:,0].sum()),
                changed=int(altered.sum()),effective_time=float(np.mean(abs(t[:,1]-t[:,0]))),
                actual=compare(t),common=compare(np.repeat(t[:,:1],2,axis=1)))


def passes(r,key,clock):
    def test(g):
        m = g[clock][key]
        return g['n']>=20 and m['varied']['mean']<min(.8*m['zero']['mean'],m['cap']['mean'])
    return r['probes'][0]['varied']['auc']>=.80 and all(test(g) for g in r['archives'])


def report():
    start = process_time()
    d,b,q,_,ref,arm,shift,files = practice.prior.samples()
    p = archive(pulse,files)
    c = archive(center,files)
    ix = np.r_[p['practice'],p['index']]
    ids = np.flatnonzero((d['panel']==0)&~np.isin(b['launch'],b['launch'][ix]))
    models = dict(cap=None,stock=practice.practice(q,ref,np.zeros(len(q),int),ids),
                  varied=practice.practice(q,ref,np.arange(len(q))%9,ids))
    limits = c['limits']
    def predict(i,m,j,u):
        return rollout(models,q[i,m,j-1],q[i,m,j],ref[i,m,j-1],ref[i,m,j],u,limits)
    def moves(i,m,j,t):
        return np.stack([d['u'][a,m,LEAD+h:LEAD+h+t] for a,h in zip(i,j,strict=True)])
    i = p['practice']
    j = np.rint(d['clock'][i,1]).astype(int)-6
    u = np.repeat(moves(i,1,j,6)[:,None],37,axis=1)
    np.testing.assert_array_equal(u[:,0,:,1:4],p['training_commands'][:,0])
    u[:,:,:,1:4] = p['training_commands']
    np.testing.assert_array_equal(q[i[:,None],9,j[:,None]+[5,6]],p['training_q'][:,0])
    probes = check_probes(predict(i,9,j,u),p)
    i = p['index']
    j = np.rint(d['clock'][i,1]).astype(int)-6
    opts = [0,2,3,4,5,6,7]
    u = np.repeat(moves(i,1,j,16)[:,None],len(opts),axis=1)
    np.testing.assert_array_equal(u[:,0,:6,1:4],p['commands'][:,0])
    u[:,:,:6,1:4] = p['commands'][:,opts]
    a = grade(arm,predict(i,9,j,u),u,p['approach'][:,opts],p['pre'][:,opts],b['start_pad'][i],j)
    i,j = c['index'],c['tick']
    u = np.stack([v[:,LEAD+h:LEAD+h+16] for v,h in zip(c['u'],j)])
    np.testing.assert_array_equal(moves(i,-1,j,16),u[:,0])
    z = grade(arm,predict(i,-1,j,u),u,c['approach'],c['pre'],b['start_pad'][i],j)
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path(practice.__file__),Path(practice.prior.__file__),
                  Path(__file__).with_name('impact_contrast.py')])
    r = dict(probes=probes,archives=[a,z],train=ids.tolist(),cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    r['passed'] = {t:[key for key in a[t] if passes(r,key,t)] for t in ('actual','common')}
    return r


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],len(r['train']))
    for p in r['probes']:
        print(p['n'],p['null'],p['active'],[p[k]['auc'] for k in ('cap','stock','varied')])
    for g in r['archives']:
        print(g['n'],g['inputs'],g['effective_time'])
        for clock in ('actual','common'):
            for k,v in g[clock].items():
                print(clock,k,np.round([v[m]['mean'] for m in ('zero','cap','stock','varied')],5),
                      round(v['varied']['cosine'],3))
