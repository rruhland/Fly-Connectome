"""CL642. Certify paired histories and derive purely optical departure labels."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import paired_vision as trial, motor_bridge as body, margin_readout as projection
from .paired_vision import ROOT,capture,public,job,digest,_read,_write


def departure(seq):
    last = False
    for i,x in enumerate(seq):
        visible = x is not None and x[1]<0 and x[4]>.5 and x[2]>.78
        if last and visible:
            return i,x[:3],x[3:6]
        last = visible
    return None


def outcomes(paths):
    seen = {}
    for key,seq in paths.items():
        packet = departure(seq)
        if packet is not None:
            seen[key] = packet
    if not seen:
        return {}
    z = projection.margins([dict(position=p,exit=v,radial=0.) for _,p,v in seen.values()])
    # CL577 units are .12 m for net clearance, .25 m for width, .30 m for depth.
    return {k:dict(t=seen[k][0],height=float(a[0]*.12),width=float(a[2]*.25-.7625),
                   depth=float(a[3]*.3)) for k,a in zip(seen,z,strict=True)}


def report():
    from scripts.experimental import tt1065_rotary_transfer as arm_model
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(trial.__file__),Path(projection.__file__),
             Path(body.__file__),arm_model.MODEL,Path(arm_model.__file__),Path(public.__file__),
             Path(job.__file__),Path(capture.__file__),job.forecast.optics.gap.DATA}
    engine = trial.archive.engine
    files.update((Path(engine.motor.__file__),engine.motor.BANK))
    arm,shift = arm_model.Arm(),job.load_shift()
    limits = engine.motor.Motor(False).limits[:,:5]
    rows,paths,cpu = [],{},0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for rec,(r,p,t) in zip(d['rows'],trial.cases(slot,files),strict=True):
            assert (rec['id'],rec['leg'])==(r['id'],r['leg'])
            samples = []
            for i,x in zip((*trial.branches(r),7),[*rec['samples'],None],strict=True):
                history = p['obs'][t:t+50] if x is None else x['obs']
                won = bool(r['side'][i])
                n = min(len(history),r['steps'][i])
                if i==7:
                    n = min(n,r['checked'])
                ref = body.references(np.array(r['u'][i][:n]),r['ref'],limits)
                for j,expected in ((2,r['q'][i][:n]),(3,ref[:n])):
                    np.testing.assert_allclose([v[j][:5] for v in history[:n]],expected,rtol=0.,atol=1.e-10)
                velocity = public.measure(arm,shift,history)
                v = None if velocity is None else velocity.tolist()
                if x is not None:
                    assert (x['branch'],x['won'],x['checked'],x['velocity'])==(i,won,n,v)
                paths[len(rows),i] = [o[1] for o in history]
                samples.append(dict(branch=i,won=won,checked=n,velocity=v))
            rows.append(dict(id=r['id'],leg=r['leg'],samples=samples))
    assert len(rows)==70
    labels = outcomes(paths)
    for j,row in enumerate(rows):
        for s in row['samples']:
            s['optical'] = labels.get((j,s['branch']))
    counts = []
    for k in range(3):
        col = [r['samples'][k] for r in rows]
        counts.append([dict(won=flag,n=len(g),reversal=sum(s['velocity'] is not None for s in g),
                        projected=sum(s['optical'] is not None for s in g),checked=sum(s['checked'] for s in g))
                       for flag in (True,False) for g in [[s for s in col if s['won']==flag]]])
    both = [r['samples'][:2] for r in rows if all(s['optical'] for s in r['samples'][:2])]
    pairs = dict(readable=len(both),same=sum(a['won']==b['won'] for a,b in both))
    print(counts,pairs)
    _write(ROOT/'results.json',dict(rows=rows,counts=counts,pairs=pairs,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
