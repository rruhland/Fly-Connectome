"""CL1350. Verify the public feedback and compare paired preparations."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import hold_success as run, throw_probe_score as checks, weak_opening_score as weak
from . import bounce_value_score as value, flight_credit_score as prior
from .flight_credit_score import body,panel,fit,sim

ROOT = run.ROOT


def blend(arcs):
    a,b = arcs
    if a is None or b is None:
        return 0.
    return min(45.,a['rise_mm'])*min(20.,b['rise_mm'])/900.


def forecast(history,r,model,weight):
    replay = panel.ref.original
    past = []
    for h in history:
        y = h['lesson']['adjusted']
        pitch = replay.replay.pitch(h)
        if y is not None:
            if pitch is not None:
                y += sum(h['prefix']['origin'])-pitch
            y *= 1-weight(h)
        past.append(dict(h,lesson=dict(h['lesson'],adjusted=y)))
    return replay.panel.continuous.base.forecast(past,dict(r,role='nearest'),model)


def audit(key,install=run.study,credit=blend,custom=None):
    cache = {}
    old = checks.check_lesson
    def observe(row,s):
        label = old(row,s)
        run.play.throw.learn(row['detections'],s)
        return label
    def weight(h):
        if h['seed'] not in cache:
            cache[h['seed']] = credit(run.bounce_value.read(h['detections']))
        return cache[h['seed']]
    def replay(history,row,model):
        return (custom or forecast)(history,row,model,weight)
    with (weak.check() if key=='new' else nullcontext(),install(key) as module,
          patch.object(checks,'check_lesson',observe),
          patch.object(panel.ref.original.height,'forecast',replay),
          patch.multiple(body,run=module,ROOT=module.ROOT)):
        if key=='long':
            body.audit('initial')
        else:
            with patch.multiple(panel,run=module,ROOT=module.ROOT,check=body.check,fit=fit):
                panel.audit('initial')


def archived(path,files):
    files.add(path)
    data = json.loads(path.read_text())
    for p,h in data['pins'].items():
        files.add(Path(p))
        assert sha256(Path(p).read_bytes()).hexdigest()==h
    return data


def compare(key,root,files,baseline,extra=None):
    module = run.MODULES[key]
    start = process_time()
    data = archived(root/key/'initial/audit.json',files)
    groups = {k:baseline['groups'][k] for k in ('online','vision')}
    waits = {k:baseline['waits'][k] for k in groups}
    groups['candidate'] = [dict(r,role='candidate') for r in data['records']]
    waits['candidate'] = data['waits']
    paths = dict(zip(('online','vision'),value.PANELS[key],strict=True),candidate=root.name+'/'+key)
    if extra:
        for name,(folder,d) in extra.items():
            paths[name] = folder
            groups[name] = [dict(r,role=name) for r in d['groups']['candidate']]
            waits[name] = d['waits']['candidate']
    traces = {}
    for name,folder in paths.items():
        for g in range(4):
            path = root.parent/folder/'initial'/f'part-{g}.json.gz'
            files.add(path)
            traces.update({(name,t['seed']):t for t in sim.play.read(path)})
    for g in range(4):
        seed = module.FIRST+g*9
        assert all(traces[k,seed]==traces['online',seed] for k in paths)
    result = prior.summarize(module,groups,traces,waits)
    del result['contrast']
    match = prior.report.earlier.study.prior.audit.matched
    result['contrasts'] = {k:match.contrast('candidate',k,groups,traces,waits)
                           for k in groups if k!='candidate'}
    optical = json.loads((weak.ref.optic.ROOT/'results.json').read_text())['rows']['desk']
    weak.ref.details(result,traces,optical)
    for name in groups:
        raw = [traces[name,r['seed']] for r in groups[name]]
        s = result['statistics'][name]
        if key!='new':
            for label in ('stable','reverse','restore','repeat'):
                del s[label]
        s['angles'] = [sum(r['prefix']['origin']) for r in raw]
        s['arcs'] = [run.bounce_value.read(r['detections']) for r in raw]
    return result,data['cpu']+process_time()-start


def main():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__)}
    archived(value.ROOT/'results.json',files)
    first = archived(weak.ROOT/'results.json',files)
    paired = archived(prior.ROOT/'results.json',files)
    result,cost = {},0.
    for key in run.MODULES:
        if not (ROOT/key/'initial/audit.json').exists():
            audit(key)
        result[key],cpu = compare(key,ROOT,files,first if key=='new' else paired[key])
        cost += cpu
    result.update(cpu=cost,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                 for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(cost)


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
