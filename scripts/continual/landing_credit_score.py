"""CL1344. Derive the most recent admissible landing correction from saved images."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import landing_credit as study, hand_release_score as ref, throw_probe_score as checks
from .hand_release_score import run,optic,panel,prior,sim,base

ROOT = study.ROOT


def forecast(history,r,model,landing,slope):
    replay = panel.ref.original
    past = []
    for h in history:
        y = h['lesson']['adjusted']
        if landing and y is not None:
            label = optic.measure(optic.lens.sim_marks(h['detections']))
            if label:
                y = (label['second']-.5*(label['activation']+label['approach']))/(slope*label['interval_ms']*.001)
        pitch = replay.replay.pitch(h)
        if pitch is not None and y is not None:
            y = y-pitch+sum(h['prefix']['origin'])
        past.append(dict(h,lesson=dict(h['lesson'],adjusted=y)))
    return replay.panel.continuous.base.forecast(past,dict(r,role='recent'),model)


def audit(name):
    old = checks.check_lesson
    slope = json.loads(run.play.PRIOR.read_text())['slope']
    def observe(row,s):
        label = old(row,s)
        run.play.throw.learn(row['detections'],s)
        return label
    def replay(history,row,model):
        return forecast(history,row,model,name=='landing',slope)
    with (patch.object(checks,'check_lesson',observe),patch.object(run,'variant',study.variant),
          patch.object(panel.ref.original.height,'forecast',replay)):
        ref.audit(name)


def main():
    source = ref.ROOT/'results.json'
    old = json.loads(source.read_text())
    files = {source,ROOT/'PROTOCOL.md',Path(study.__file__),Path(__file__),*map(Path,old['pins'])}
    for name in study.MODES:
        if not (ROOT/name/'initial/audit.json').exists():
            audit(name)
    with patch.object(run,'variant',study.variant),patch.object(ref,'ROOT',ROOT):
        groups,traces,waits,cpu = ref.data(study.MODES,files)
    start = process_time()
    for name in run.MODES:
        groups[name] = old['groups'][name]
        waits[name] = old['waits'][name]
        with run.variant(name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
    for g in range(4):
        seed = run.FIRST+9*g
        assert all(traces[name,seed]==traces['vision',seed] for name in groups)
    result = prior.summarize(run,groups,traces,waits)
    del result['contrast']
    match = prior.report.earlier.study.prior.audit.matched
    result['contrasts'] = {k:match.contrast('landing',k,groups,traces,waits)
                           for k in groups if k!='landing'}
    ref.details(result,traces,json.loads((optic.ROOT/'results.json').read_text())['rows']['desk'])
    result.update(cpu=cpu+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
