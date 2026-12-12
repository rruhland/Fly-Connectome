"""Use the achieved offset of a stroke as a label for its direct movement."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt803_intercept_response as R
from .tt4_transfer_trial import _read,_write,_hash

E,M,C,U,T = R.E,R.M,R.C,R.E.A.U,R.E.A.T
J = T.M.F.D.E.T.J
ROOT = Path('artifacts/tt807_achieved_offset')
PLAN = ROOT/'protocol.json'
ROLES = ('original','translated','goal','shuffle')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (R,E,M,C,T,J,T.L,T.Q,U.R,R.T)]
    files += [Path(__file__),R.PLAN,E.PLAN,R.ROOT/'summary.json',T.BANK,U.E.F.CPP]
    files += [Path(g['file']) for g in T.M.F.check()['games']]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use the achieved signed contact offset of every TT742 donor from later '
        'encoders with the same incoming public sight at +10. Translate demonstration '
        'inputs by minus that offset, or augment with x,z offset and request centered '
        'contact. Control permutes achieved goals. All rules act at onset using current '
        'sights only. Keep TT788 ending and body feedback. Screen on TT803 edge cases '
        'plus one nearest other ordinary win from the same game when available. '
        'Stratification uses baseline result and later information, never part of controller. '
        'Historical model diagnostic before any consideration of using failures as lessons.',
        gate='Require original agreement >=85%, >=8 net, <=3 losses, >=4 real lateral '
        'failures also rescued, no opening losses, better than shuffle, >=2 panels '
        'positive before a broader transfer study. No tuning on this panel.'))


def bank(m):
    achieved = []
    for g in T.M.F.check()['games']:
        for h,t,*_ in T.M.F.D.E.T.examples(g):
            achieved.append(R.T.observed(m,h[t]['x'],h[t-10:t+11]))
    a = np.stack(achieved)
    assert a.shape==(960,3) and np.all(np.isfinite(a))
    with np.load(T.BANK) as z:
        x,y = z['x'],T.Q.code(z['drives'])
    translated = x.copy()
    translated[:,:,:3] -= a[:,None,:]/[160,310,120]
    def add(a):
        return np.concatenate([x,np.broadcast_to(a[:,None,[0,2]]/40.,(len(x),11,2))],axis=2)
    models = [[J.Prior(v,y) for v in keys.transpose(1,0,2)] for keys in
              (translated,add(a),add(np.random.default_rng(807).permutation(a)))]
    return models,a


def cases(m):
    wanted = _read(R.ROOT/'summary.json')['rows']
    for name,i in sorted({(v['panel'],v['i']) for v in wanted}):
        _,g = E.game(name,i)
        flagged = {(v['j'],v['k']) for v in wanted if (v['panel'],v['i'])==(name,i)}
        entries = {}
        for j,p in enumerate(g['points']):
            for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                if v['eligibility'].get('slow'):
                    continue
                h = w['pre']+w['ticks'][:11]
                r = dict(panel=name,i=i,j=j,k=k,paid=v['legal'],first=k==0 and not p['opening_count'],
                         lateral=p['card']['exposure']=='lateral',rim=(j,k) in flagged)
                entries[j,k] = (r,h,T.L.key(h[14]['x']))
        keep = flagged.copy()
        for key in sorted(flagged):
            others = [k for k,(r,h,x) in entries.items() if k not in keep and r['paid']]
            if others:
                keep.add(min(others,key=lambda k:np.linalg.norm(entries[k][2]-entries[key][2])))
        for k in sorted(keep):
            yield entries[k][:2]


def drives(m,models,h):
    out = [E.A.drive(m,h)]
    keys = [T.L.key(v['x']) for v in h[14:]]
    for group in models:
        codes = np.array([p.predict(x if p.x.shape[1]==6 else np.r_[x,0.,0.])
                          for p,x in zip(group,keys,strict=True)])
        decoded = T.Q.decode(codes)
        out.append(np.vstack([decoded[j,j:j+1 if j<10 else 20] for j in range(11)]))
    return out


def grade(m,h,d):
    def action(j,x,q,prev,ref):
        return m.actor.act('optical',d[j],q,prev,ref,m.limits)
    body = U.R.prepare(U.T.grader,h,m.limits,action)
    end,_ = m.readout(C.Memory('carry'),h[-1]['x'],*body,d[10:])
    return U.E.grade(U.T.grader,end[None],m.actor.gain,*body,m.limits[0])[0].tolist()


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    m = M.Motor()
    models,a = bank(m)
    print(a.shape,np.quantile(np.linalg.norm(a,axis=1),[.1,.5,.9]),flush=True)
    U.E.F.compiled()
    U.init()
    out = []
    for r,h in cases(m):
        out.append(dict(r,grades=[grade(m,h,d) for d in drives(m,models,h)]))
    s = R.stats(out)
    assert sum(v['rim'] for v in out)==70
    panels = {k:R.stats([v for v in out if v['panel']==k]) for k in E.PANELS}
    def gate(i):
        return (s['agree']>=.85*s['n'] and s['legal'][i]>=s['legal'][0]+8 and
                s['legal'][i]>s['legal'][3] and s['lost'][i]<=3 and s['lateral'][i]>=4 and
                not s['opening'][i] and sum(v['legal'][i]>v['legal'][0] for v in panels.values())>=2)
    ok = list(filter(gate,[1,2]))
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,pooled=s,panels=panels,
        advance=ok,rows=out,achieved=a.tolist(),cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
