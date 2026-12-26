"""CL1357. Direct pitch increments with predicted movement from prior commands."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import drop_practice as base, profile_evidence, servo_profile

ROOT = Path('artifacts/cl1357_residual_motion')
MODEL = ROOT/'fit.json'
TABLE = servo_profile.PRIOR


def observe(body,steps):
    for t in steps:
        q = t['encoder']
        body.tick(t['issued'][1:4],q if len(q)==3 else q[1:4])


def responses(folder,role,files):
    initial = json.loads(TABLE.read_text())['broad']
    out = {}
    for g in range(4):
        p = ROOT.parent/folder/f'part-{g}.json.gz'
        files.add(p)
        with gzip.open(p) as source:
            rows = [r for r in json.load(source) if r['role']==role and r['offer']<8]
        assert [r['offer'] for r in rows]==list(range(8))
        model = profile_evidence.Response(initial)
        table = model.w.copy()
        for r in rows:
            observe(model,r['warm'])
            if not r['offer']:
                warm = model.w.copy()
            observe(model,r['idle'])
            observe(model,r['prefix']['prep'])
            for i,t in enumerate(r['trace']):
                if t['started']:
                    # Deliberately end before seeing even the release sample.
                    current = model.w.copy().reshape(3,8)
                    out[r['seed']] = dict(online=current,table=table.reshape(3,8),warm=warm.reshape(3,8),
                                          crossed=current[[1,0,2]])
                    observe(model,r['trace'][i:])
                    break
                observe(model,[t])
    return out


def features(w):
    """Effect at the next interval and over the following two intervals."""
    k = np.asarray(w,float)
    if k.shape!=(3,8) or not np.isfinite(k).all():
        raise ValueError('Need eight response taps per joint')
    later = np.pad(k,((0,0),(0,2)))
    return k[:,1:],later[:,2:9]+later[:,3:10]


def correction(weights,h,history,kernels):
    near,later = (np.einsum('nij,ij->ni',history,x) for x in kernels)
    # A full increment is eight encoder counts. Shared terms reflect coupled motion.
    x = [near/8,later/16,near.mean(axis=1,keepdims=True)/8,later.mean(axis=1,keepdims=True)/16]
    b = np.exp(-.5*((np.arange(-9,10,2)-h)/2.5)**2)
    a = weights.reshape(-1,4,10)@b
    return sum(a[:,i:i+1]*v for i,v in enumerate(x))


def act(r,weights,prior,time,update,model,kernel):
    o = np.array(r['params'][111:114])
    a = np.asarray(r['response'])
    if a.ndim==2:
        a = a[:,:3].sum(axis=1)
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    u = np.zeros((len(weights),3))
    v = u.copy()
    history = np.zeros((*u.shape,7))
    taps = features(kernel)
    tape = r['commands'][0]
    out = np.broadcast_to(tape,(len(weights),len(tape),5)).copy()
    for j in range(r.get('lock',0),r['length']):
        if update and j==update[0]:
            _,time,prior = update
        h = time-j
        if h< -10:
            break
        base_d = base.prior.change(model,h,prior,r['incoming'],a,o,u,v)
        delta = np.floor(correction(weights,h,history,taps)+.5)
        d = np.clip(base_d+delta,np.maximum(-8,v-7),np.minimum(8,v+7))
        y = np.clip(u+d,lo,hi)
        out[:,j,1:4] = y+o
        v,u = y-u,y
        history[:,:,1:] = history[:,:,:-1].copy()
        history[:,:,0] = v
    out[:,j+int(h>=-10):,1:4] = (u+o)[:,None]
    return out


def evaluate(test,model,w,examples):
    total = np.zeros(len(w))
    hits = np.zeros((len(w),2),int)
    for r,level,opening,time,update in examples:
        u = act(r,w,opening,time,update,model,r['kernel'])
        p = r['params'].copy()
        p[109] = level
        v,z,x,t,_ = test(p,u)[:,1:3].transpose(2,0,1)
        wins = np.cumprod((v>.05)&(z>=.045),axis=1)
        quality = (t>0)*(.25+.60*np.clip(z/.055,0,1.3)+.24*np.clip(v/.23,-.4,1.)-.22*x/.076)
        rough = np.diff(u[:,:21,1:4],n=2,axis=1,prepend=np.broadcast_to(p[111:114],(len(w),2,3)))
        total += 1.15*wins[:,0]+quality[:,0]+1.55*wins[:,1]+quality[:,1]*(.4+.6*wins[:,0])
        total -= .012*(rough**2).mean(axis=(1,2))
        hits += wins
    return total/len(examples),hits


def main():
    start = process_time()
    parent = json.loads(base.MODEL.read_text())
    files = {Path(__file__),Path(profile_evidence.__file__),ROOT/'PROTOCOL.md',TABLE,base.MODEL,*map(Path,parent['pins'])}
    profiles = responses('cl1327_uncertain_drop/original','online',files)
    profiles.update(responses('cl1321_landing_bias','nearest',files))
    rows = [dict(r,kernel=profiles[r['seed']]['online']) for r in base.prior.practice()]
    assert [r['seed'] for r in rows]==parent['training']
    rng = np.random.default_rng(135700)
    model = np.array(parent['motor']['one'])[None]
    center = np.zeros(40)
    best = center
    bank = [center]
    scale = np.full(40,1.6)
    with base.prior.early.data.fork.runtime() as test:
        for _ in range(32):
            cases = [base.example(rows[i],rng) for i in rng.choice(len(rows),28,replace=False)]
            w = center+scale*rng.normal(size=(80,len(center)))
            w[0],w[1] = best,center
            y,_ = evaluate(test,model,w,cases)
            elite = w[np.argsort(-y,kind='stable')[:10]]
            best = elite[0]
            center = .25*center+.75*elite.mean(axis=0)
            scale = np.maximum(.11,.45*scale+.55*elite.std(axis=0))
            bank.extend([center,best])
        rng = np.random.default_rng(135701)
        y,n = evaluate(test,model,np.array(bank),[base.example(r,rng) for _ in range(5) for r in rows])
        i = int(y.argmax())
    result = dict(training=parent['training'],w=bank[i].tolist(),index=i,score=y.tolist(),wins=n.tolist(),
                  cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                                for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(n[0],n[i],i,y[0],y[i],result['cpu'])


if __name__=='__main__':
    main()
