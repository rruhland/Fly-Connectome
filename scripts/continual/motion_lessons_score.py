"""CL1228. Reduce teacher traces to unsequenced camera, movement and outcome examples."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import motion_lessons as run
from .response_return_score import original,linear,paired,last,sim
from .motion_lessons import ROOT,ROLES

BANK = ROOT/'examples.json'
DEFAULT = .6591383105664117


def point(t,old,origin,delta,prior):
    e = t['effect']
    if not t['started'] or t['stopped']:
        return
    cue = (e['cue'] or e['request']) if e['n'] else t['opening']
    contact = e['n']+1+int(bool(e['cue'])) if e['n'] else 2
    if not cue or contact>3:
        return
    h = (cue['time']-t['obs']['now']-.5)*30
    if h < -1.5:
        return
    q = np.asarray(t['encoder'])/linear.STEP
    v = cue['rise'] if 'rise' in cue else -cue['incoming']
    law = e['ratio'] or prior or DEFAULT
    return [float(x) for x in (contact,h/1.5,(old-origin).mean()/14,(old-q).mean()/10,
                                delta.mean()/8,(v-1.4)/.35,(law-DEFAULT)/.09)]


def records(r,prior):
    active = [h['speed']>.05 and h['rise']>=.045 for h in r['contacts']]
    second = active[1:2]==[True]
    pair = active[1:3]==[True,True]
    origin = np.array(r['prefix']['origin'][1:4])/linear.STEP
    old = origin
    delta = np.zeros(3)
    cut = None
    lesson = run.teachers()[r['seed'],r['level']] if r['level'] else (None,[])
    assert lesson[0]==r['teacher']
    for j,t in enumerate(r['trace']):
        if t['readout'] and cut is None:
            cut = j
        now = np.array(t['issued'][1:4])/linear.STEP
        if cut is not None and j-cut<30 and not t['stopped']:
            desired = old+lesson[1][j-cut]
            low = np.maximum(np.maximum(-34,origin-34),old-8)
            high = np.minimum(np.minimum(34,origin+34),old+8)
            np.testing.assert_array_equal(now,np.clip(desired,low,high))
            x = point(t,old,origin,delta,prior)
            if x:
                yield x,(now-old).tolist(),1. if pair else .2 if second and x[0]==2 else .025
        delta,old = now-old,now


def extract():
    rows,counts = [],{}
    for g in range(4):
        data = sim.play.read(run.path(g))
        for k in ROLES:
            hist = [r for r in data if r['role']==k]
            for r,v in zip(hist,last.replay(hist),strict=True):
                rows.extend(records(r,v['prior']))
                hits = [c['speed']>.05 and c['rise']>=.045 for c in r['contacts']]
                if r['level']:
                    n = counts.setdefault(k,[0,0,0,0])
                    for j in range(4):
                        n[j] += int(hits[1:1+j]==[True]*j)
    # Canonical ordering discards trajectory ordering and membership.
    return sorted(rows),counts


def verify(g):
    start = process_time()
    read = sim.play.read
    rows = read(run.path(g))
    for k in ROLES:
        v = [r for r in rows if r['role']==k]
        assert [r['level'] for r in v]==[.66 if k=='medium' else .76]*8+[None]
        def subset(path):
            return v if path==run.path(g) else read(path)
        with (patch.object(sim.play,'read',subset),patch.multiple(original,run=run,ROLES=(k,)),
              patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
            original.verify(g)
    return process_time()-start


def main():
    start = process_time()
    bank,counts = extract()
    payload = json.dumps(bank,allow_nan=False)+'\n'
    if BANK.exists():
        assert BANK.read_text()==payload
    else:
        BANK.write_text(payload)
    print(len(bank),counts,flush=True)
    with ProcessPoolExecutor(4) as pool:
        cpu = sum(pool.map(verify,range(4)))
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),ROOT/'PROTOCOL.md',
             run.SOURCE,BANK,*map(Path,json.loads(run.SOURCE.read_text())['pins']),*[run.path(g) for g in range(4)]}
    d = dict(examples=len(bank),counts=counts,cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
