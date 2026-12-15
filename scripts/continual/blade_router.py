"""CL096. Replay feedback only on ordinary choices with a visible crossing."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import vertical_gap as g
from .vertical_gap import b,cap,entry,m,_read,_write,digest

ROOT = Path('artifacts/cl096_blade_prediction')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'choices.json'
ROLES = ('original','fixed','carry','single','median','frozen','cold','wins','faults','oracle')


def features(tick,u,f,limits):
    q,ref = [np.asarray(tick[k])[:5] for k in ('q','ref')]
    stride,lo,hi = limits[:,:5]
    path = np.vstack([ref,ref+np.cumsum(stride*u,axis=0)])
    np.clip(path,lo,hi,out=path)
    t = f[2]*15
    def at(s):
        return np.array([np.interp(s,np.arange(len(path)),col) for col in path.T])
    return np.r_[1.,(q-[0.,-1.5,-1.25,.8,0.])/.4,(ref-q)/.1,
                 (at(t)-ref)/.4,(at(t)-at(t-4))/.2,(f-[0.,1.,1.2])/[.2,.2,.3]]


def play(episodes,limits,role):
    flight = m.Residual(14)
    blade = m.Residual(24)
    rows = []
    for r,tick,u,z in episodes:
        training = r['panel']=='practice'
        if training and role=='cold':
            continue
        x,base = np.array(r['key']),np.array(r['base'])
        if role in ('original','fixed','single','median'):
            f = np.array(r['median' if role=='median' else 'single'])
        else:
            f = base+flight.predict(x)
        v = features(tick,u,f,limits)
        guess = 1.+blade.predict(v)[0]
        high = False
        if not training:
            high = (False if role=='original' else f[1]>1.04 if role=='fixed' else
                    r['gap'][-1]>76 if role=='oracle' else f[1]-guess>.076)
            rows.append(dict(n=r['n'],high=bool(high),estimate=guess,ball=f.tolist(),trained=blade.count))
        if high or (not training and (role=='frozen' or (role=='wins' and not r['paid'])
                                      or (role=='faults' and r['paid']))):
            continue
        flight.observe(x,np.array(r['seen'])-base)
        blade.observe(v,np.array([z-1.,0.,0.]))
    return rows


def prepare():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body,tt2054_live_policy as player
    start = process_time()
    src = g.ROOT/'results.json'
    d = _read(src)
    assert all(digest(k)==h for k,h in d['pins'].items())
    files = {src,body.MODEL,player.BANK,b.DATA,entry.DATA,PLAN,g.prior.ROOT/'results.json',Path(__file__)}
    files.update(Path(o.__file__) for o in (g,m,cap,cap.fixed.base,player,body))
    arm = body.Arm()
    with np.load(b.DATA) as f,np.load(player.BANK) as bank0,np.load(entry.DATA) as opt:
        earlier,bank,shift = dict(f),dict(bank0),opt['shift'][2]
    native,_,_ = g.prior.load()
    idx = np.flatnonzero(native['original'])
    path = cap.ROOT/'cuts-0-0.npz'
    files.add(path)
    with np.load(path) as f:
        limits = f['limits']
    episodes = []
    for r in d['rows']:
        n = r['n']
        training = r['panel']=='practice'
        if training:
            a,_,i,j,k = earlier['index'][n]
            src = b.PANELS[a][1]/f'fixed-{i:02}.json.gz'
        else:
            h = idx[n]
            a,slot,i,j,k = native['index'][h]
            src = cap.source(a,slot,i)
            assert np.ceil(15*r['seen'][2])<60*native['approach'][h,0]
        files.add(src)
        point = _read(src)['points'][j]
        seq = point['windows'][k]['ticks']
        tick = {name:np.array(v) for name,v in seq[0].items()}
        u = (earlier['u'][n] if training else cap.fixed.base.motion(player,tick,limits,bank,native['amount'][h]))
        t = 15*r['seen'][2]
        end = int(np.ceil(t))
        refs = np.stack([row['ref'][:5] for row in seq[:end+1]])
        np.testing.assert_allclose(np.diff(refs,axis=0),limits[0,:5]*u[:end],atol=1.e-9)
        z = np.interp(t,np.arange(end+1),arm.pose([row['q'] for row in seq[:end+1]])[:,2])+shift
        if not training:
            np.testing.assert_allclose(r['gap'][-1],1000*(r['seen'][1]-z),atol=1.e-8)
        episodes.append((r,tick,u,z))
    decisions = {name:play(episodes,limits,name) for name in ROLES}
    _write(DATA,dict(cpu=process_time()-start,decisions=decisions,
                     pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    prepare()
