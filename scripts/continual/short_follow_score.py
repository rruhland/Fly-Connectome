"""CL1339. Verify short drops against the CL1330 physical and visual checks."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import short_follow as run, changing_arm_score as body
from .short_follow import ROOT
from .changing_arm_score import report,sim,base,fit,panel


def audit():
    with (patch.multiple(panel,run=run,ROOT=ROOT,check=body.check,fit=fit),
          patch.object(body,'run',run)):
        panel.audit(run.MODE)


def main():
    sources = [run.previous.ROOT/'results.json',body.ROOT/'results.json']
    path = ROOT/run.MODE/'audit.json'
    if not path.exists():
        audit()
    a = json.loads(path.read_text())
    files = {*sources,path,Path(__file__),ROOT/'PROTOCOL.md',*(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    for p,digest in a['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==digest
        files.add(Path(p))
    start = process_time()
    old = json.loads(sources[0].read_text())
    traces = {('follow',r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    groups = dict(follow=[dict(r,role='follow') for r in a['records']])
    waits = dict(follow=a['waits'])
    for k in ('original','frozen'):
        groups[k] = old['groups'][k]
        waits[k] = old['waits'][k]
        with patch.object(run.previous,'MODE',k):
            traces.update({(k,r['seed']):r for g in range(4) for r in sim.play.read(run.previous.path(g))})
    earlier = report.earlier
    raw = subprocess.check_output(['git','show',panel.cover.lens.DESK])
    assert sha256(raw).hexdigest()==old['desk_hash']
    real = panel.cover.physical(raw)
    d = dict(source=old['source'],desk_hash=old['desk_hash'])
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        data = [traces[name,r['seed']] for r in rows]
        s['coverage'] = panel.cover.examine(real,data)
        s['sizes'] = [panel.size(r) for r in data]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['weak'] = [(r['contacts'][1]['rise'] if len(r['contacts'])>=2 else 0.)
                     for r in data if r['level']==min(run.LEVEL)]
        print(name,s['all'],s['sustained'],s['coverage']['standard']['coverage'],flush=True)
    for g in range(4):
        seed = run.FIRST+g*9
        a0,b = [traces[k,seed] for k in ('follow','frozen')]
        assert a0['prefix']==b['prefix']
        for x,y in zip(a0['trace'],b['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                break
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('follow',k,groups,traces,waits)
                      for k in ('frozen','original')}
    holds = [dict(r,role='follow') for r in a['holds']]
    earlier.base.save(ROOT,files,d,groups,waits,holds,a['cpu']+process_time()-start)


if __name__=='__main__':
    main()
