"""CL1328. Capture each of the updating CL1327 feedback histories for diagnosis."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import uncertain_drop as run, sliding_impact as fork

ROOT = Path('artifacts/cl1328_low_energy')
DATA = ROOT/'starts.json'


def capture(job):
    mode,g = job
    with (patch.object(run,'MODE',mode),patch.object(fork,'run',run),
          patch.object(run,'FRICTION',run.prior.prior.FRICTION,create=True)):
        rows,cpu = fork.capture(g)
        raw = [r for r in run.play.sim.play.read(run.path(g)) if r['role']=='online' and r['offer']<8]
        for r,record in zip(rows,raw,strict=True):
            assert r['seed']==record['seed']
            r['panel'] = mode
            v = record['trace'][r['cut']:][:r['length']]
            t = v[0]
            r['h'] = 30*(t['opening']['time']-.5-t['obs']['now'])
            r['ratio'] = t['opening']['ratio']
            r['response'] = t['readout']['weights']
            r['incoming'] = -t['effect']['request']['incoming']
            r['revision'] = next((i for i,t in enumerate(v) if t['effect']['n']),None)
    return rows,cpu


def main():
    start = process_time()
    jobs = [(name,g) for name in ('original','learned') for g in range(4)]
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(capture,jobs))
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
