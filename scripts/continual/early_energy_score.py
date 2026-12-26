"""CL1210. Compare visible flight estimates on public prefixes."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
from . import early_energy as model

ROOT = Path('artifacts/cl1210_early_energy')
SOURCES = {'1199_frame_play':'guided','1186_grip_pose_play':'measured','1164_short_margin':'wide'}
GRAVITY = ROOT.parent/'cl666_motion_frame/results.json'
G = -json.loads(GRAVITY.read_text())['symmetric'][0][3]


def inspect(r):
    trace = r['trace']
    detector = model.Rising(G,r['delay_ms']*.001)
    out = {}
    for t in trace:
        e = t['effect']
        now = t['obs']['now']+.5
        if e['n']:
            out['confirmed'] = dict(at=now,time=e['request']['time'])
            break
        deadline = None
        if t['opening']:
            deadline = e['request']['time']
            out.setdefault('original',t['opening'])
        for sample in t['obs']['samples']:
            info = detector.observe(now,sample,deadline)
            if info is not None:
                out.setdefault('first',info['pair'])
                if info['frame']:
                    out.setdefault('frame',info['frame'])
                if info['count']==2:
                    out['second'] = info['pair']
                out['peak'] = info['peak']
                out['latest'] = info['pair']
                out['receipt'] = now
    contacts = r['contacts']
    return dict(seed=r['seed'],level=r['level'],switch=r['offer'] in (3,6),forecast=out,
                time=contacts[1]['time']+.5 if len(contacts)>1 else None)


def assess(records):
    scores = {}
    for key in ('first','frame','second','latest','peak','confirmed'):
        samples = []
        for r in records:
            f,t = r['forecast'],r['time']
            if t is None or not all(k in f for k in (key,'confirmed','original')):
                continue
            at = f['receipt'] if key=='peak' else f[key]['at']
            samples.append(dict(seed=r['seed'],lead=1000*(t-at),gain=1000*(f['confirmed']['at']-at),
                   error=1000*(f[key]['time']-t),baseline=1000*(f['original']['time']-t)))
        if not samples:
            continue
        scores[key] = dict(n=len(samples),late=sum(t['lead']<=0 for t in samples),
                    earlier=sum(t['gain']>33.33 for t in samples),
                    lead=median(t['lead'] for t in samples),gain=median(t['gain'] for t in samples),
                    bias=median(t['error'] for t in samples),mae=median(abs(t['error']) for t in samples),
                    prior=median(abs(t['baseline']) for t in samples))
    return dict(n=len(records),observed=sum(r['time'] is not None for r in records),
                estimates=sum('first' in r['forecast'] for r in records),scores=scores)


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),GRAVITY}
    panels = {}
    for key,role in SOURCES.items():
        rows = []
        for i in range(4):
            path = ROOT.parent/f'cl{key}/part-{i}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows.extend(inspect(r) for r in json.load(f) if r['role']==role and r['level'] is not None)
        assert len(rows)==32
        panels[role] = dict(records=rows,all=assess(rows),weak=assess([r for r in rows if r['level']<=.57]),
                            switch=assess([r for r in rows if r['switch']]))
        for k,x in panels[role]['all']['scores'].items():
            print(role,k,*[round(x[field],2) for field in ('n','earlier','lead','gain','bias','mae','prior')])
    d = dict(panels=panels,cpu=process_time()-start,
           pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
