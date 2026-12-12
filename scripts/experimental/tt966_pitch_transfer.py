"""Test if the direct player can identify which low-speed exits need a pitch change."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt964_short_exits as T,tt697_anticipated_contact as K
from .tt4_transfer_trial import _read,_write,_hash

P,Y,F,S = T.P,T.F.Y,T.F,T.S
A,C = T.A,T.C
ROOT = Path('artifacts/tt966_pitch_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(T.ROOT/'summary.json')['advance']==[4]
    pins = _read(T.PLAN)['pins']
    files = [Path(__file__),Path(K.__file__),T.PLAN,T.ROOT/'summary.json']
    jobs = []
    for i,h in enumerate(_read(F.ROOT/'early.json')['files']):
        f = F.ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        jobs.append(dict(f=str(f),i=i))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,
        method='All TT957 eligible swings. Reconstruct the actual '
        'movement at +10 with public state and credit updates. Require '
        'a committed ten-drive stroke and a TT890 sample. Compare to '
        'less pitch, slower closing, reversed pitch. Score binary practice '
        'from the full untruncated drives, not signed command anchors. '
        'Forecast the paddle movement and contact on the original action '
        'from the public motor response. Compare predicted slope above '
        'one against original and against learning an action by sign of '
        'vertical contact offset and predicted slope. Learn per bin from '
        'earlier trials, use score gains minus twice losses. '
        'No deployment or fresh evidence.',
        gate='Require >=98 percent reference agreement. To test live '
        'require >=3 net wins and <=1 loss with no lost opening, '
        'first for the fixed slope rule, then for sequential learning '
        'if that fails. Otherwise stop these rules.'))


def sample(m,move,x,q,prev,ref):
    v = P.public_sample(dict(ticks=[None]*10+[dict(x=x)]))
    if v is None or move.slow or (move.choice or {}).get('early'):
        return None
    d = move.block if move.route and move.route['use'] else move.d[10:]
    if len(d)!=10:
        return None
    _,_,path = m.predict(x,q,prev,ref,d)
    z = K.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    offset = z[3]
    slope = int(z[-2]>z[-3])
    return d,v,z,2*int(offset>0)+slope


def assess(a,env,m,move,w,c,pt,impulse):
    h = w['ticks']
    if len(h)<=10:
        return None
    prev = np.array(w['pre'][-1]['q'])
    for j,r in enumerate(h[:11]):
        x,q,ref = r['x'],np.array(r['q']),np.array(r['ref'])
        u = move.step(j,x,q,prev,ref,m.limits)
        assert u.tolist()==pt['actions'][w['t']+j]
        if j<10:
            prev = q
    v = sample(m,move,x,q,prev,ref)
    if v is None:
        return None
    d,opt,z,group = v
    assert np.array_equal(a.joints,q)
    args = (m.actor.gain,q,prev,ref,m.limits[0])
    edits = np.zeros((4,32,5))
    edits[1,:10] = -P.effects_to_joints(m.mapper,impulse,q,prev,opt,np.eye(4)[3])
    edits[2,:10] = -P.effects_to_joints(m.mapper,impulse,q,prev,opt,np.eye(4)[2])
    edits[3] = -edits[1]
    edits[:,:10] += d
    legal,_,rates = C.teacher(env,edits,args)
    return dict(group=group,z=z.tolist(),legal=legal.astype(int).tolist(),paid=c['legal'])


def path(i):
    return ROOT/f'game-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot+2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Y.motor('early')
    with np.load(P.RESPONSE) as data:
        impulse = data['response']
    with Y.course(a),S.C.NEAR.local.partner.enabled([]):
        for job in p['jobs']:
            i = job['i']
            if i%2!=slot:
                continue
            f = path(i)
            if not f.exists():
                ts = process_time()
                g = _read(Path(job['f']))
                mem = Y.G.Memory('carry',g['start'])
                rows = []
                for j,pt in enumerate(g['points']):
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
                    t = 0
                    for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                        while t<w['t']+10:
                            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
                            assert not end and not cap
                            t += 1
                        m.pre = w['pre']
                        r = assess(a,env,m,Y.Select(m,mem),w,c,pt,impulse)
                        if r is not None:
                            rows.append(dict(r,j=j,k=k))
                        mem.update(c['eligibility'],c['legal'])
                assert mem.state()==g['end']
                _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-ts))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            print(i,len(z['rows']),sum(r['paid']!=r['legal'][0] for r in z['rows']),flush=True)


def score(rows):
    counts = np.zeros((4,4))
    actions = []
    for r in rows:
        g,y = r['group'],np.array(r['legal'])
        actions.append([0,g%2,int(np.argmax(counts[g])),1,2,3])
        diff = y-y[0]
        counts[g] += diff+np.minimum(diff,0)
    scores = np.array([np.array(r['legal'])[a] for r,a in zip(rows,actions,strict=True)])
    lost = scores<scores[:,:1]
    opening = [r['k']==0 for r in rows]
    return dict(actions=actions,counts=counts.tolist(),scores=scores.sum(0).tolist(),
                lost=lost.sum(0).tolist(),opening=lost[opening].sum(0).tolist())


def report():
    files,rows,cpu = [],[],0.
    for b in _read(PLAN)['jobs']:
        f = path(b['i'])
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(f))
        rows.extend(z['rows'])
        cpu += z['cpu']
    agree = sum(r['legal'][0]==r['paid'] for r in rows)
    s = score(rows)
    ok = [j for j in (1,2) if agree>=.98*len(rows) and s['scores'][j]>=3+s['scores'][0]
          and s['lost'][j]<=1 and not s['opening'][j]]
    print(len(rows),agree,s['scores'],s['lost'],s['opening'],ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,n=len(rows),agree=agree,
                         s=s,advance=ok,cpu=cpu))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
