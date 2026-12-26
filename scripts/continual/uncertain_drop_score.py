"""CL1327. Verify all three histories and optical coverage."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import uncertain_drop as run, sliding_switch_score as ref, desk_coverage as cover
from .uncertain_drop import ROOT,BANK
from .sliding_switch_score import report,sim,base
from .sliding_drop_score import size

MODES = dict(original=('online',),learned=('online','constant'))


def verify(job):
    name,g = job
    roles = MODES[name]
    with (patch.multiple(run,MODE=name,ROLES=roles),patch.multiple(ref,run=run,ROLES=roles)):
        return ref.verify(g)


def main():
    sources = [BANK,run.prior.ROOT/'results.json',ROOT.parent/'cl1326_apparent_bounce/results.json']
    files = {*sources,Path(__file__),Path(run.__file__),Path(ref.__file__),
             *(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    earlier = report.earlier
    traces,groups,waits,d,holds,cpu = {},{},{},{},[],0.
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        for name,roles in MODES.items():
            jobs = [(name,g) for g in range(4)]
            records,held,h,a,c = earlier.panel.panel.collect(pool.map(verify,jobs),roles)
            cpu += c
            d[name] = a
            def key(k):
                return 'original' if name=='original' else k
            for k in roles:
                groups[key(k)] = [dict(r,role=key(k)) for r in records[k]]
                waits[key(k)] = held[k]
            holds.extend(dict(r,role=key(r['role'])) for r in h)
            with patch.object(run,'MODE',name):
                files.update(run.path(g) for g in range(4))
                traces.update({(key(r['role']),r['seed']):r for g in range(4)
                               for r in sim.play.read(run.path(g))})
    raw = subprocess.check_output(['git','show',cover.lens.DESK])
    d.update(source=cover.lens.DESK,desk_hash=sha256(raw).hexdigest())
    real = cover.physical(raw)
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        data = [traces[name,r['seed']] for r in rows]
        s['coverage'] = cover.examine(real,data)
        s['sizes'] = [size(r) for r in data]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['prior'] = [r['optical_prior'] for r in data]
        print(name,s['all'],s['sustained'],s['coverage']['standard']['coverage'],flush=True)
    for g in range(4):
        seed = run.FIRST+g*9
        a,b = [traces[k,seed] for k in ('online','original')]
        assert a['prefix']==b['prefix']
        for x,y in zip(a['trace'],b['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                break
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ('original','constant')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
