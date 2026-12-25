"""CL990. Measure apparent acceleration without consulting anything past a grant."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import descent_shape as run,local_contrast_panel as challenge,release_identity as envelope
from .descent_shape import ROOT,sim,job
from .cross_view_score import score

FRESH = ROOT/'frames.json.gz'
ARCHIVE = challenge.ROOT/'panel.json.gz'


def assess(frames):
    marks = []
    for d in frames:
        gate = d['gate']
        t = gate['stamp']
        assert t<=gate['read']
        if d['ball']:
            marks.append((t,*d['ball']))
        if not gate['verified']:
            continue
        begin = gate['continuity'][0]['began']
        scale = .020/median(r[3] for r in marks[:5])
        seq = [(t,y*scale) for t,x,y,_ in marks if t>=begin]
        a = None
        if len(seq)>=3:
            time,height = np.asarray(seq).T
            dt = time-time.mean()
            design = np.column_stack([np.ones(len(time)),dt,.5*dt**2])
            fit,_,rank,_ = np.linalg.lstsq(design,height,rcond=None)
            if rank==3:
                a = float(fit[-1])
        return dict(read=gate['read'],n=len(seq),acceleration=a,original=True,
                    veto=a is None or a>=4.905,strict=a is not None and a>=4.905)
    return dict(read=None,n=0,acceleration=None,original=False,veto=False,strict=False)


def evaluate(seed,kind,frames,deadline):
    decision = assess(frames)
    extra = envelope.replay(frames)['grants']['either'] is not None
    return dict(seed=seed,kind=kind,deadline=deadline,**decision,envelope=extra,
                combined=decision['veto'] and extra)


def summarize(rows):
    def counts(k):
        selected = [r for r in rows if r[k]]
        return dict(timely=sum(r['kind'] in challenge.POS and 0<=r['read']<r['deadline'] for r in selected),
                    positive=sum(r['kind'] in challenge.POS for r in selected),
                    false=sum(r['kind'] in challenge.NEG for r in selected),
                    twins=sum(r['kind']==challenge.TWIN for r in selected),
                    errors=dict(Counter(r['kind'] for r in selected if r['kind'] in challenge.NEG)))
    return {k:counts(k) for k in ('original','envelope','veto','strict','combined')}


def grade(panels):
    detail = {k:summarize(v) for k,v in panels.items()}
    event, = [r for r in panels['cl989'] if r['seed']==98924]
    assert event['original'] and event['kind']=='carry'
    checks = {}
    for k in ('veto','strict'):
        fresh = [detail[name] for name in ('same_clock','new_clock')]
        checks[k] = dict(event=not event[k],
                         preserve=all(s[k]['positive']==s['original']['positive'] for s in detail.values()),
                         catches=sum(s['original']['false']-s[k]['false'] for s in fresh)>=2,
                         held=not any(s[k]['false'] for s in fresh))
    return dict(detail=detail,checks=checks,event=event)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',FRESH,ARCHIVE,job.pair.host.CAL,
             *[Path(m.__file__) for m in (run,run.source,run.panel,run.identity_gap,envelope,challenge,run.sim.play.desk)]}
    panels = {}
    for study,role in [(run.source.base.source,'recall'),(run.source.base,'chain'),(run.source,'chain')]:
        name = study.ROOT.name.split('_')[0]
        scores = study.ROOT/'results.json'
        files.add(scores)
        archive = json.loads(scores.read_text())
        allowed = {r['seed']:r['gate'] is not None for r in archive['groups'][role]}
        allowed.update({r['seed']:r['allowed'] for r in archive['waits'][role]})
        releases = []
        for g in range(4):
            path = study.path(g)
            assert score.base.digest(path)==archive['pins'][str(path)]
            files.add(path)
            for r in sim.play.read(path):
                if r['role']!=role:
                    continue
                deadline = r['contacts'][0]['time'] if r['contacts'] else float(0.)
                item = evaluate(r['seed'],'carry' if r['level'] is None else 'drop',r['detections'],deadline)
                assert item['original']==allowed.pop(r['seed'])
                releases.append(item)
        assert not allowed
        panels[name] = releases
    rows = sim.play.read(ARCHIVE)['fresh']
    panels['cl872'] = [evaluate(r['seed'],r['kind'],r['frames'],r['deadline']) for r in rows]
    for r,m in zip(rows,panels['cl872'],strict=True):
        assert r['roles']['original']['first']==m['read']
        assert bool(r['roles']['original']['checked'] is not None)==m['envelope']
    for r in sim.play.read(FRESH):
        name = 'same_clock' if r['acquisition']==98924 else 'new_clock'
        panels.setdefault(name,[]).append(evaluate(r['seed'],r['kind'],r['frames'],r['deadline']))
    results = grade(panels)
    results.update(panels=panels,cpu=process_time()-start,
                   pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(results,allow_nan=False)+'\n')
    print(results['checks'],results['event'],results['cpu'])
    for name,p in results['detail'].items():
        print(name,[(r['positive'],r['timely'],r['false'],r['twins']) for r in p.values()])


if __name__=='__main__':
    main()
