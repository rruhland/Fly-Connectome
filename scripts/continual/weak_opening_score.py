"""CL1346. Reconstruct both controllers and compare to the paired prior histories."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import weak_opening as study, hand_release_score as ref, lift_choice_fit as fit
from .weak_opening import train,run,ROOT


@contextmanager
def check():
    with (study.study(),patch.object(fit,'MODEL',train.MODEL),patch.object(fit.fit,'MODEL',train.MODEL),
          patch.object(ref,'ROOT',ROOT)):
        yield


def main():
    src = ref.ROOT/'results.json'
    old = json.loads(src.read_text())
    sources = [src,train.ROOT/'results.json']
    files = {Path(__file__),Path(study.__file__),ROOT/'PROTOCOL.md',*sources,
             *(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    with check():
        groups,traces,waits,cpu = ref.data(run.MODES,files)
    start = process_time()
    for name in run.MODES:
        k = 'old_'+name
        groups[k] = [dict(r,role=k) for r in old['groups'][name]]
        waits[k] = old['waits'][name]
        with run.variant(name):
            traces.update({(k,r['seed']):r for g in range(4) for r in ref.sim.play.read(run.path(g))})
        for g in range(4):
            seed = run.FIRST+9*g
            a,b = traces[name,seed],traces[k,seed]
            assert a['prefix']==b['prefix'] and a['calibration']==b['calibration']
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    break
    result = ref.prior.summarize(run,groups,traces,waits)
    match = ref.prior.report.earlier.study.prior.audit.matched
    result['contrasts'] = dict(memory=result.pop('contrast'))
    for k in run.MODES:
        result['contrasts'][k] = match.contrast(k,'old_'+k,groups,traces,waits)
    ref.details(result,traces,json.loads((ref.optic.ROOT/'results.json').read_text())['rows']['desk'])
    result.update(cpu=cpu+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        with check():
            ref.audit(sys.argv[1])
    else:
        main()
