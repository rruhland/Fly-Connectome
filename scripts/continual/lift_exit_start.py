"""CL1333. Reconstruct the activated histories of CL1330."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import energy_play as run, sliding_impact as fork

ROOT = Path('artifacts/cl1333_lift_exit')
DATA = ROOT/'starts.json'


def capture(g):
    # One release decision occurred after contact. Start its physical fork
    # one interval earlier and preserve that first resting command in edits.
    reader = run.play.sim.play.read
    def earlier(path):
        for r in reader(path):
            for i,t in enumerate(r['trace']):
                if t['started']:
                    if r['contacts'][0]['time']<=t['obs']['now']:
                        assert r['contacts'][0]['time']>r['trace'][i-1]['obs']['now']
                        r['trace'][i-1]['started'] = True
                    break
            yield r
    with (patch.object(fork,'run',run),
          patch.object(run,'FRICTION',run.prior.prior.FRICTION,create=True)):
        with patch.object(run.play.sim.play,'read',earlier):
            rows,cpu = fork.capture(g)
        raw = [r for r in run.play.sim.play.read(run.path(g)) if r['role']=='online' and r['offer']<8]
        for r,record in zip(rows,raw,strict=True):
            assert r['seed']==record['seed']
            if 'params' not in r:
                continue
            v = record['trace'][r['cut']:][:r['length']]
            r['lock'] = next(i for i,t in enumerate(v) if t['started'])
            t = v[r['lock']]
            r['h'] = r['lock']+30*(t['opening']['time']-.5-t['obs']['now'])
            r['ratio'] = t['opening']['ratio']
            r['response'] = t['readout']['weights']
            r['incoming'] = -t['effect']['request']['incoming']
            r['revision'] = next((i for i,t in enumerate(v) if t['effect']['n']),None)
    return rows,cpu


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(capture,range(4)))
    rows = sum(packs,[])
    with fork.runtime() as test:
        audit = fork.verify(test,rows)
    source = run.ROOT/'results.json'
    files = {source,Path(__file__),ROOT/'PROTOCOL.md',*map(Path,json.loads(source.read_text())['pins'])}
    d = dict(rows=rows,audit=audit,cpu=process_time()-start+sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    DATA.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(audit,d['cpu'])


if __name__=='__main__':
    main()
