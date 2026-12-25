"""CL1101. Estimate residual arrival error from an observed change of flight."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import arrival_clock as cam

ROOT = Path('artifacts/cl1101_flight_context')
TAPES = ((909,'carry'),(914,'carry'),(930,'original'),(1099,'current'),(1066,'current'))
ROLES = ('logged','inward','context','frozen','cold','inward_fixed','inward_cold')
SCALE = np.array([.03,.03,.01,.15,.15,.25])
K = 4


def packet(x):
    return x is not None and x[4]<-.85 and x[1]>cam.PLANE and x[2]>.78


def key(track,home,q,t,f,context):
    # t indexes the cue. Track ends on the fourth subsequent write.
    assert t+K==len(track)-1 and packet(track[t])
    a = track[t]
    raw,bounce = cam.flight(a)
    h = 0
    while h<t and packet(track[t-h-1]):
        h += 1
    def shift(j):
        if j<0 or not packet(track[j]):
            return np.zeros(6)
        try:
            g,b = cam.flight(track[j])
        except ValueError:
            # A weak first inward estimate can fall short of the plane.
            return np.zeros(6)
        dt = (j-t)/60
        if not b or (dt>=0 and bounce<=dt):
            return np.zeros(6)
        g[2] += dt
        return np.clip((g-raw)/SCALE,-4.,4.)
    # Pre-cue contrast and forecast change since cue.
    features = np.r_[1.,(f-[0,1.05,.4,0,-3.5,0])/[.25,.2,.10,1,1,1.5],
                     min(1.,h/8),np.clip((raw-f)/SCALE,-4.,4.),
                     shift(t-min(h,4)),shift(t+K)]
    if not context:
        return features
    past = [(j,x) for j,x in enumerate(track[:t]) if x is not None and x[4]>.85]
    if not past:
        return np.r_[features,np.zeros(13)]
    j,x = past[-1]
    prior = (np.array(x)-[0,1.2,1.,0,3.,1.])/[.5,.4,.3,1.5,1.,2.]
    return np.r_[features,np.clip(np.r_[1.,prior,(t-j)/12,np.subtract(q,home)[:5]/.03],-4.,4.)]


class Online:
    def __init__(self):
        self.memory = None
        self.n = 0

    def read(self,x):
        return np.zeros(6) if not self.n else x@self.memory.coef

    def write(self,x,error):
        if self.memory is None:
            self.memory = cam.Memory(len(x))
        self.memory.observe(np.zeros(6),x/3,np.clip(error/SCALE,-4.,4.)/3)
        self.n += 1


def observe(g):
    moves = iter(g['requests'])
    offset = 0
    for p in g['points']:
        obs = p['obs']
        start = 0
        for j in range(p['offers']):
            r = next(moves)
            t = r['tick']-offset
            v = r['revision']
            f = np.array(r['choice']['f'])
            x = [o[1] for o in obs[start:t+K+1]]
            assert len(x)==t-start+K+1
            pred = f.copy()
            if v['length']<=4:
                df = v['gain']*v['weight']*np.array(v['delta'])
                if f[2]+df[2]>0:
                    pred += df
            keys = [key(x,obs[0][3],obs[t][2],t-start,f,flag) for flag in (False,True)]
            later = v.get('later')
            if later is not None:
                h = v['learned_at']
                assert h>K
                at,y = cam.measurement([o[1] for o in obs[t:t+h+1]])
                assert at==h
                np.testing.assert_allclose(later,y,atol=1.e-10,rtol=0.)
            yield j,pred,keys,later,bool(p['placements']['delivered'][j]['near_landed'])
            start = t+K+1
        offset += len(obs)
    assert next(moves,None) is None


def read(i,k,files):
    p = next(Path('artifacts').glob(f'cl{i}_*/{k}/live-*.json.gz'))
    files.add(p)
    games = json.loads(gzip.decompress(p.read_bytes()))['games']
    assert all(g['complete'] for g in games)
    return games


def roll(games,initial):
    models = [None,*deepcopy(initial),deepcopy(initial[1]),Online(),deepcopy(initial[0]),Online()]
    rows = []
    for i,g in enumerate(games):
        for j,pred,keys,label,won in observe(g):
            outs = {}
            for k,m in zip(ROLES,models,strict=True):
                x = keys[int(k in ('context','frozen','cold'))]
                change = m.read(x) if j and m else np.zeros(6)
                outs[k] = (pred+np.clip(change,-2.,2.)*SCALE).tolist()
            rows.append(dict(game=i,leg=j,label=label,won=won,pred=outs))
            if j and label is not None:
                for k,m in zip(ROLES,models,strict=True):
                    if k in ('inward','context','cold','inward_cold'):
                        m.write(keys[int(k in ('context','cold'))],label-pred)
    return rows,models[1:3]


def compare(rows,k):
    def metric(seq):
        if not seq:
            return None
        d = np.abs([np.subtract(r['pred'][k],r['label']) for r in seq])
        return dict(n=len(seq),mae=float((d[:,:3]/SCALE[:3]).mean()),units=(1000*d[:,:3].mean(0)).tolist())
    hits = [r for r in rows if r['leg'] and r['label'] is not None]
    games = sorted({r['game'] for r in hits})
    return dict(all=metric(hits),opening=metric([r for r in rows if not r['leg'] and r['label'] is not None]),
                missed=metric([r for r in hits if not r['won']]),first=metric(hits[:5]),
                games=[metric([r for r in hits if r['game']==i]) for i in games])


def screen(stats,a,b):
    gains = []
    passes = 0
    for z in stats.values():
        if z[a]['all']['mae']<=.9*z[b]['all']['mae']:
            passes += 1
        for x,y in zip(z[a]['games'],z[b]['games'],strict=True):
            gains.append((y['mae']-x['mae'])*x['n'])
    return dict(panels=passes,gain=sum(gains),omit=sum(gains)-max(gains))


def main():
    start = process_time()
    files = {Path(__file__),Path(cam.__file__),ROOT/'PROTOCOL.md'}
    used = set()
    stats,groups = {},{}
    for i,k in TAPES:
        games = read(i,k,files)
        keys = [g['points'][0]['card']['id'] for g in games]
        assert len(set(keys))==len(keys) and used.isdisjoint(keys)
        used.update(keys)
        if i==909:
            _,initial = roll(games,[Online(),Online()])
            continue
        rows,_ = roll(games,initial)
        groups[i] = rows
        z = stats[i] = {k:compare(rows,k) for k in ROLES}
        print(i,len(rows),sum(r['label'] is None for r in rows),[round(z[k]['all']['mae'],4) for k in ROLES])
    checks = {a+'_'+b:screen(stats,a,b) for a,b in [('context','inward'),('context','logged'),
              ('context','frozen'),('context','cold'),('inward','logged'),('inward','inward_fixed'),('inward','inward_cold')]}
    d = dict(groups=groups,stats=stats,checks=checks,training=initial[0].n,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
