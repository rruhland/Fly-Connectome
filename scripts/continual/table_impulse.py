"""CL085. Try the drop impulse estimator on visible table strokes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import face_entry as entry,live_roll as play,live_wing as wing,impulse_roll as impulse
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl085_table_impulse')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'readings.json'


def observe(arm,shift,ticks,start,outgoing):
    t,r = entry.measure(ticks,arm,shift)[2]
    if not np.isfinite(t):
        return dict(t=None,r=None,estimate=None,reason='missing_entry')
    result = dict(t=float(t),r=float(r),estimate=None,reason='missing_outgoing')
    later = [(i-start,x) for i,x in outgoing if x is not None and i-start>t and x[4]>0.]
    if not later:
        return result
    j,x = later[0]
    i = int(t)
    prev = ticks[i]['x']
    assert prev is not None and prev[4]<-.85
    q = (1.-t+i)*np.array(ticks[i]['q'])+(t-i)*np.array(ticks[min(i+1,len(ticks)-1)]['q'])
    change = np.subtract(x[3:6],prev[3:6])+[0,0,9.81*(j-i)/60]
    result.update(estimate=impulse.angle(arm,q,change),reason='seen',delay=float(j-t))
    return result


def archives(files):
    for role in play.ROLES:
        for slot in range(4):
            yield role,slot,play.folder(slot,role),None
    changed = wing.ROOT/'results.json'
    files.add(changed)
    items = _read(changed)['contrasts']
    yield 'drive',0,wing.ROOT/'nearest/direct',{(i,r['j'],r['k']) for i,r in enumerate(items) if r}
    for k,(_,folder) in enumerate(entry.b.PANELS):
        yield 'neutral',k,folder,'earned'


def windows(folder,subset,files):
    paths = folder/'fixed.json'
    files.add(paths)
    for i,h in enumerate(_read(paths)['files']):
        file = folder/f'fixed-{i:02}.json.gz'
        files.add(file)
        assert digest(file)==h
        for j,p in enumerate(_read(file)['points']):
            for k,window in enumerate(p['windows']):
                key = (i,j,k)
                if subset=='earned' and not k or isinstance(subset,set) and key not in subset:
                    continue
                yield key,window,p


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    meta = entry.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    with np.load(entry.DATA) as f:
        shift = f['shift']
    files = {PLAN,Path(__file__),meta,entry.DATA,body.MODEL}
    files.update(Path(o.__file__) for o in (body,entry,play,wing,impulse,entry.pass_check))
    records = []
    for role,slot,folder,subset in archives(files):
        for key,w,_ in windows(folder,subset,files):
            m = observe(arm,shift,w['ticks'],w['t'],w.get('outgoing') or [])
            records.append(dict(role=role,slot=slot,key=list(key),**m))
    _write(DATA,dict(cpu=process_time()-start,records=records,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
