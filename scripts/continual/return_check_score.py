"""CL1388. Paired movement and performance, including expiry under comparable windows."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import return_check as run, return_play_score as study, rebound_play_score as verify
from .return_check import ROOT,MODES
from .return_play_score import expiry,paired


def audit(name):
    with run.setting(name) as player:
        if name=='previous':
            with patch.object(verify,'ROOT',player.ROOT):
                verify.audit('neutral')
        else:
            with patch.object(study,'ROOT',ROOT):
                study.audit(name)


def movement(r):
    metrics = expiry(r)
    if metrics is None:
        return None
    end = paired.extract(r)[-1]['i']
    tail = [s for s in r['trace'] if s['i']>=end][:5]
    if len(tail)==5:
        for k in ('issued','measured'):
            q = np.array([s[k] for s in tail])
            metrics[k+'_path'] = float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
            metrics[k+'_max'] = float(abs(q-q[0]).max())
    return metrics


def compare(folder,data):
    groups = data['groups']
    traces = {}
    for name in groups:
        if name!='previous':
            path = folder/name
        elif folder==ROOT:
            path = folder/'original/neutral'
        else:
            path = run.old.ROOT/'neutral'
        for g in range(4):
            traces.update({(name,r['seed']):r for r in verify.sim.play.read(path/f'part-{g}.json.gz')})
    stats = {}
    for k,rows in groups.items():
        stats[k] = {r['seed']:movement(traces[k,r['seed']]) for r in rows}
    paired_tail = [seed for seed in stats['carry'] if all(v.get(seed) and 'measured_path' in v[seed] for v in stats.values())]
    same = {k:{m:float(np.median([v[j][m] for j in paired_tail])) for m in
               ('issued_path','measured_path','issued_max','measured_max')} for k,v in stats.items()}
    return dict(n=len(paired_tail),matched=same,rows=stats),traces


def main():
    sources = [run.new.ROOT/'results.json',run.old.ROOT/'results.json',ROOT/'PROTOCOL.md',
               Path(__file__),Path(run.__file__),Path(study.__file__),Path(verify.__file__)]
    prior = json.loads(sources[0].read_text())
    files = {*sources,*map(Path,prior['pins'])}
    groups,waits = {},{}
    cpu = 0.
    for name in MODES:
        with run.setting(name) as player:
            path = player.path(0).parent/'audit.json'
        if not path.exists():
            audit(name)
        a = json.loads(path.read_text())
        files.add(path)
        for p,h in a['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==h
            files.add(Path(p))
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
        cpu += a['cpu']
    t = process_time()
    tail,traces = compare(ROOT,dict(groups=groups))
    before,_ = compare(run.new.ROOT,prior)
    for g in range(4):
        seed = run.FIRST+9*g
        a = traces['carry',seed]
        assert a==traces['neutral',seed]
        b = traces['previous',seed]
        assert all(a[k]==b[k] for k in ('prefix','warm','idle','cue','x'))
        for x,y in zip(a['trace'],b['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                break
    earlier = verify.report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [verify.results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:verify.results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['weak'] = verify.results.base.count([r for r in rows if r['level']==min(run.LEVEL)])
        print(name,s['all'],s['sustained'])
    contrasts = {k:earlier.study.prior.audit.matched.contrast('carry',k,groups,traces,waits)
                 for k in stats if k!='carry'}
    for name in ('neutral','previous'):
        pair = {k:[] for k in ('carry',name)}
        for r in groups[name]:
            blocks = {k:paired.extract(traces[k,r['seed']]) for k in pair}
            n = min(map(len,blocks.values()))
            if n:
                for k,b in blocks.items():
                    pair[k].append(paired.measure(b[:n],'issued'))
        contrasts[name]['issued'] = {k:paired.totals(v) for k,v in pair.items()}
    result = dict(groups=groups,waits=waits,statistics=stats,contrasts=contrasts,tail=tail,before=before,
                  cpu=cpu+process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
