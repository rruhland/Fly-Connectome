"""CL1332. Independently reconstruct the response from numeric Ready feedback."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import drop_body as run, startup_body as startup, energy_play_score as panel
from .drop_body import ROOT,MODES
from .energy_play_score import report,sim,base

check_motor = panel.check


def check(rows,g,policy):
    model = startup.arm.Profile()
    for row in rows:
        # Give the unchanged CL1330 arithmetic check the new response source
        # on a copy. The full trace and calibrated feedback are audited separately.
        weights = model.model.w.reshape(3,8).tolist()
        trace = [dict(t,readout=dict(t['readout'],weights=weights)) if t['readout'] else t
                 for t in row['trace']]
        check_motor([dict(row,trace=trace)],g,policy)
        if run.MODE=='online' and row['level'] is not None:
            tape,_ = startup.reader.native(startup.ready.convert(row))
            if tape:
                model.follow(tape)


def audit(name):
    with patch.multiple(panel,run=run,ROOT=ROOT,check=check):
        panel.audit(name)


def main():
    sources = [run.previous.ROOT/'results.json',startup.ROOT/'results.json']
    files = {*sources,Path(__file__),Path(panel.__file__),*(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    earlier = report.earlier
    old = json.loads(sources[0].read_text())
    traces,groups,waits,d,holds,cpu = {},{},{},{},[],0.
    for name in MODES:
        path = ROOT/name/'audit.json'
        if not path.exists():
            audit(name)
        a = json.loads(path.read_text())
        files.add(path)
        for p,digest in a['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==digest
            files.add(Path(p))
        cpu += a['cpu']
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
        holds.extend(dict(r,role=name) for r in a['holds'])
        with patch.object(run,'MODE',name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
    start = process_time()
    for name,k in (('original','original'),('calibrated','online')):
        groups[name] = [dict(r,role=name) for r in old['groups'][k]]
        waits[name] = old['waits'][k]
        with patch.object(run.previous,'MODE',k):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.previous.path(g))})
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['body'] = [next((t['energy']['body'] for t in traces[name,r['seed']]['trace']
                           if t.get('energy')),None) for r in rows]
        print(name,s['all'],s['sustained'],flush=True)
    for g in range(4):
        seed = run.FIRST+g*9
        assert traces['online',seed]==traces['frozen',seed]
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ('frozen','calibrated','original')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in MODES:
        audit(sys.argv[1])
    else:
        main()
