"""CL1521. Recover CL1519 release state before counterfactual practice."""
import json
from pathlib import Path
from types import SimpleNamespace

from . import response_preload_play as job
from .response_preload import src,old

ROOT = Path('artifacts/cl1521_preload_feedback')
PREFIX = ROOT/'prefix.json'


def main():
    source = SimpleNamespace(condition=lambda g,m:job.condition(g,'base'),path=lambda g,m:job.path(g,'base'))
    sim = old.fork.sim
    constants = sim.constants()
    weights = json.loads(sim.FIT.read_text())['fits']
    files = [Path(__file__),Path(src.__file__),ROOT/'PROTOCOL.md',Path(job.__file__),job.JS,
             sim.CPP,old.fork.CONTACT,sim.FIT,Path(sim.__file__),Path(old.fork.__file__)]
    rows = []
    for g in range(4):
        rows.extend(src.capture(source,g,sim,constants,weights))
        files.append(job.path(g,'base'))
        print(g,len(rows),job.base.cpu(),flush=True)
    with old.fork.runtime() as test:
        proof = old.fork.verify(test,rows)
    assert len(rows)==24
    with PREFIX.open('x') as f:
        json.dump(dict(rows=rows,proof=proof,pins=src.pins(files),cpu=job.base.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
