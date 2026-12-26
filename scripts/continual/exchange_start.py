"""CL1338. Exact continuous replay and compressed branches for changing arms."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np
from . import changing_arm as run, sliding_impact as fork, arm_cycle_score as cycle

ROOT = Path('artifacts/cl1338_exchange_effect')
DATA = ROOT/'starts.json'
SCRIPT = Path(__file__).with_suffix('.cjs')


def capture(g):
    sim = fork.sim
    shell = subprocess.check_output
    raw = sim.parameters
    def dispatch(args,**kwargs):
        if args==['node','-r','./scripts/continual/fast_impact.cjs',SCRIPT]:
            args = ['node',SCRIPT]
        return shell(args,**kwargs)
    def parameters(r,setup,constant,k,group):
        p = raw(r,setup,constant,k,group)
        gains = np.array(json.loads(cycle.GAINS.read_text())['gain'])
        if bool(run.play.job.run.alternate(g)) ^ (3<=r['offer']<6):
            gains = gains[[1,0,2]]
        p[31:58] = gains.ravel().tolist()
        return p
    with (patch.object(run,'MODE','initial'),patch.object(fork,'run',run),
          patch.object(run,'FRICTION',run.prior.prior.prior.FRICTION,create=True),
          patch.object(sim,'parameters',parameters),patch.object(sim.base,'SCRIPT',SCRIPT),
          patch.object(subprocess,'check_output',dispatch)):
        rows,cpu = fork.capture(g)
        history = run.play.sim.play.read(run.path(g))
        for r,t in zip(rows,history[:8],strict=True):
            assert r['seed']==t['seed']
            r['offer'] = t['offer']
            if 'params' not in r:
                continue
            tape = t['trace'][r['cut']:][:r['length']]
            a = tape[0]
            r['incoming'] = a['opening']['rise']/a['opening']['ratio']
            r['time'] = a['choice']['h']
            r['initial'] = a['choice']['body']
            r['update'] = next(([j,30*x['effect']['request']['time']-15-r['params'][107],x['effect']['ratio']]
                                for j,x in enumerate(tape) if x['effect']['n']==1 and x['effect']['request']
                                and x['effect']['ratio'] is not None),None)
            r['ticks'] = sum(x['choice'] is not None and x['choice']['alpha'] is not None for x in tape)
    return rows,cpu


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(capture,range(4)))
    rows = sum(packs,[])
    with fork.runtime() as test:
        audit = fork.verify(test,rows)
    source = run.ROOT/'results.json'
    files = {source,Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',*map(Path,json.loads(source.read_text())['pins'])}
    d = dict(rows=rows,audit=audit,cpu=process_time()-start+sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    DATA.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(audit,d['cpu'])


if __name__=='__main__':
    main()
