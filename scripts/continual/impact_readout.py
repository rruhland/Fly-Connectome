"""CL166. Public-only, post-action observations of the moving racket and ball."""
from pathlib import Path
from time import process_time
import numpy as np
from . import signed_gap as gap, wrist_grid_score as grid,grip_switch as grip,arc_deck,pan_deck
from .signed_gap import _read,_write,digest

ROOT = Path('artifacts/cl166_impact_readout')
DATA = ROOT/'observations.npz'
ARCHIVES = ('stock','later','sweep','grip87','grip88')


def flight(v,dt):
    """A short signed flight interval. A negative step reverses the observed flight."""
    x = np.array(v,float)
    h = dt/max(1,int(np.ceil(abs(dt)*240)))
    for _ in range(max(1,int(np.ceil(abs(dt)*240)))):
        x *= 1-.13*h*np.linalg.norm(x)
        x[2] -= 9.81*h
    return x


def encounter(arm,shift,ticks):
    m = gap.measure(ticks,arm,shift)
    t = m[0]
    if not np.isfinite(t) or t<1:
        return None
    j = int(t)
    x = ticks[j]['x']
    if x is None or x[4]>=-.85:
        return None
    # Surface velocity under a small rotation and translation of the blade.
    q = np.asarray(ticks[j]['q'][:5])
    prev = np.asarray(ticks[j-1]['q'][:5])
    r = q if j+1==len(ticks) else np.asarray(ticks[j+1]['q'][:5])
    pose = arm.pose([prev,q,q+(t-j)*(r-q)])
    sign = np.sign(pose[2,4])
    n = sign*pose[2,3:]
    center = (pose[1,:3]-pose[0,:3])*60
    dn = (pose[1,3:]-pose[0,3:])*60*sign
    offset = m[1:4]
    velocity = center+np.cross(np.cross(n,dn),offset-n*(offset@n-.006))
    incoming = flight(x[3:6],(t-j)/60)
    return dict(time=t,entered=bool(m[4]),offset=offset,n=n,velocity=velocity,center=center,
                incoming=incoming,q=q+(t-j)*(r-q),dq=(q-prev)*60)


def labels(t,start,packets):
    targets = np.full((3,3),np.nan)
    delays = np.full(2,np.nan)
    for k,j in enumerate((0,4)):
        if j>=len(packets):
            continue
        h,x = packets[j]
        dt = (h-start-t)/60-.010
        delays[k] = dt
        if not 0<dt<=.40 or x is None or x[4]<=.85 or any(b[0]<=a[0] for a,b in zip(packets[:j],packets[1:j+1])):
            continue
        targets[k] = flight(x[3:6],-dt)
        if k:
            targets[2] = x[3:6]
    return targets,delays


def windows(files):
    d,_,pins = grid.load()
    files.update(pins)
    for i,(group,panel,slot,n,j,k) in enumerate(d['index']):
        source = grid.optical.new if group else grid.optical.old
        path = source.source(panel,slot,n)
        files.add(path)
        p = _read(path)['points'][j]
        assert p['card']['id']==d['launch'][i]
        yield 0,group,slot,p,int(k),int(d['first'][i]),0
    for a,deck in enumerate((arc_deck,pan_deck,grip.live,grip),1):
        for panel in range(2 if a<=2 else 1):
            folder = deck.Deck(panel).root if a<=2 else deck.ROOT
            result = folder/'results.json'
            files.add(result)
            stamps = _read(result)['pins']
            role = ('stock','pan','zero','zero')[a-1]
            for slot in range(4):
                path = folder/f'case-{slot}'/role/'direct'
                meta = path/'fixed.json'
                assert stamps[str(meta)]==digest(meta)
                files.add(meta)
                for i,h in enumerate(_read(meta)['files']):
                    src = path/f'fixed-{i:02}.json.gz'
                    assert digest(src)==h
                    files.add(src)
                    choices = None
                    if a==2:
                        receipt = path/'choices.json'
                        assert stamps[str(receipt)]==digest(receipt)
                        files.add(receipt)
                        choices = iter(_read(receipt)[i])
                    first = True
                    for p in _read(src)['points']:
                        for k in range(len(p['windows'])):
                            yield a,panel,slot,p,k,int(first),next(choices) if a==2 else 0
                            first = False
                    if choices is not None:
                        assert next(choices,None) is None


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    arm = body.Arm()
    files = {Path(__file__),body.MODEL,ROOT/'PROTOCOL.md',gap.DATA,gap.ROOT/'checks.json'}
    files.update(Path(o.__file__) for o in (gap,grid,grid.optical,arc_deck,pan_deck,grip,grip.live,body))
    with np.load(gap.DATA) as f:
        shift = f['shift']
    rows = []
    for a,b,s,p,k,first,action in windows(files):
        w = p['windows'][k]
        v = encounter(arm,shift,w['ticks'])
        if v is None:
            v = dict(time=np.nan,entered=False,**{z:np.full(5 if z in ('q','dq') else 3,np.nan)
                     for z in ('n','velocity','offset','center','incoming','q','dq')})
        packets = w.get('outgoing',[])
        targets,delay = labels(v['time'],w['t'],packets)
        rows.append(dict(a=a,b=b,slot=s,launch=p['card']['id'],leg=k,first=bool(first),action=action,
                         won=p['credit'][k]['legal'],packets=len(packets),delay=delay,target=targets,**v))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
