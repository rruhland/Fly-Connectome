"""CL1369. Offline reconstruction. Never changes the player's authorization clock."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import surface_feedback as run, sliding_impact as fork, lift_choice as longer

ROOT = Path('artifacts/cl1369_release_runway')
DATA = ROOT/'starts.json'


def capture(g):
    # Feed a copy with the fork marker earlier only to the archived physics extractor.
    reader = run.play.sim.play.read
    def marker(path):
        for row in reader(path):
            t = row['trace']
            if any(s['started'] for s in t):
                assert t[16]['i']==1 and not t[16]['started']
                t[16]['started'] = True
            yield row
    with (patch.object(fork,'run',run),patch.object(run,'MODE','online'),
          patch.multiple(run,spin=run.panel.spin,offers=run.panel.offers,
                         FRICTION=run.panel.prior.prior.prior.FRICTION,create=True)):
        with patch.object(run.play.sim.play,'read',marker):
            rows,cpu = fork.capture(g)
        for r,raw in zip(rows,list(reader(run.path(g)))[:8],strict=True):
            assert r['seed']==raw['seed']
            if 'params' in r:
                r['lock'] = next(j for j,s in enumerate(raw['trace'][r['cut']:]) if s['started'])
                assert raw['trace'][r['cut']+r['lock']]['obs']['allowed']
                assert r['params'][107]==1
    return rows,cpu


def measure(row):
    h,t = row['contacts'],row['trace']
    def hit(i):
        return len(h)>i and h[i]['speed']>.05 and h[i]['rise']>=.045
    start = next((s['i'] for s in t if s['started']),None)
    second = next((s['i'] for s in t if s['effect']['n']>=2),None)
    third = h[2] if len(h)>2 else None
    margin = 30*third['time']-second if third and second is not None else None
    return dict(seed=row['seed'],level=row['level'],start=start,second=second,third=third,
                powered=hit(1),pair=hit(1) and hit(2),margin=margin,
                first=30*h[0]['time']-start if start is not None else None)


def summary(rows):
    active = [r for r in rows if r['powered']]
    hits = [r['third'] for r in active if r['third']]
    margins = [r['margin'] for r in active if r['margin'] is not None]
    return dict(offers=len(rows),started=sum(r['start'] is not None for r in rows),
                lead=float(np.median([r['first'] for r in rows if r['first'] is not None])),
                powered=len(active),contacts=len(hits),seen=len(margins),
                before=sum(v>0 for v in margins),two=sum(v>=2 for v in margins),
                rise=float(np.median([r['rise'] for r in hits])) if hits else None,
                speed=float(np.median([r['speed'] for r in hits])) if hits else None,
                high=sum(r['rise']>=.045 for r in hits),up=sum(r['speed']>.05 for r in hits),
                pairs=sum(r['pair'] for r in rows))


def main():
    start = process_time()
    sources = [p/'results.json' for p in (run.ROOT,longer.ROOT)]
    files = {Path(__file__),ROOT/'PROTOCOL.md',*sources,*[Path(p) for f in sources for p in json.loads(f.read_text())['pins']]}
    observed,stats = {},{}
    for name,folder in [('short',run.ROOT/'online'),('long',longer.ROOT/'fixed')]:
        obs = observed[name] = [measure(r) for g in range(4)
            for r in run.play.sim.play.read(folder/f'part-{g}.json.gz') if r['offer']<8]
        assert len(obs)==32
        for level in sorted({r['level'] for r in obs}):
            stats[level] = summary([r for r in obs if r['level']==level])
            print(level,stats[level],flush=True)
    with ProcessPoolExecutor(4) as pool:
        sets,cpu = zip(*pool.map(capture,range(4)))
    rows = sum(sets,[])
    with fork.runtime() as test:
        audit = fork.verify(test,rows)
    d = dict(rows=rows,audit=audit,observed=observed,stats=stats,cpu=process_time()-start+sum(cpu),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    DATA.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(audit,d['cpu'])


if __name__=='__main__':
    main()
