"""CL1343. Replay public calibration, movements and optical outcomes."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from types import SimpleNamespace

from . import hand_release as run, flight_credit_score as prior, release_path as optic
from .flight_credit_score import body,sim,base,fit,panel

ROOT = run.ROOT


def audit(name):
    module = panel.ref.original.height
    context = patch.object(module,'forecast',prior.forecast) if name=='vision' else nullcontext()
    with run.variant(name) as install,context:
        replay = SimpleNamespace(**vars(run))
        replay.setup = install
        with (patch.object(body,'run',replay),
              patch.multiple(panel,run=replay,ROOT=run.ROOT,check=body.check,fit=fit)):
            panel.audit('initial')


def data(names,files):
    groups,waits,traces,cpu = {},{},{},0.
    for name in names:
        path = ROOT/name/'initial/audit.json'
        if not path.exists():
            audit(name)
        a = json.loads(path.read_text())
        cpu += a['cpu']
        files.add(path)
        for p,h in a['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==h
            files.add(Path(p))
        with run.variant(name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
    return groups,traces,waits,cpu


def details(result,traces,ref):
    for name,s in result['statistics'].items():
        rows = result['groups'][name]
        for key,f in [('stable',lambda r:r['group']<2),('reverse',lambda r:r['group']>=2 and 3<=r['offer']<6),
                      ('restore',lambda r:r['group']>=2 and r['offer']>=6),
                      ('repeat',lambda r:r['offer'] not in (0,3,6) or r['group']<2 and r['offer']>0)]:
            s[key] = base.count([r for r in rows if f(r)])
        history = []
        for g in range(4):
            raw = [traces[name,r['seed']] for r in rows if r['group']==g]
            assert [r['offer'] for r in raw]==list(range(8))
            history.extend(optic.forecast({r['seed']:optic.lens.sim_marks(r['detections']) for r in raw}))
        s['images'] = optic.summarize(history,ref)
        s['paths'] = history
        s['sizes'] = [panel.size(traces[name,r['seed']]) for r in rows]
        print(name,s['images']['coverage'],s['images']['medians'],flush=True)


def main():
    desk = optic.ROOT/'results.json'
    src = prior.ROOT/'results.json'
    files = {desk,src,ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__),
             *[Path(p) for source in (desk,src) for p in json.loads(source.read_text())['pins']]}
    groups,traces,waits,cpu = data(run.MODES,files)
    start = process_time()
    result = prior.summarize(run,groups,traces,waits)
    details(result,traces,json.loads(desk.read_text())['rows']['desk'])
    result.update(cpu=cpu+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
