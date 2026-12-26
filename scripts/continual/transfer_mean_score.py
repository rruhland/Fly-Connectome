"""CL1193. Verify every motion and reconstruct the prior in the dense reference."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import transfer_mean as run,release_span_score as height
from .transfer_mean import ROOT,ROLES
from .release_span_score import panel,span,prior,sim,base,study,replay


def verify(g):
    start = process_time()
    original = panel.continuous.dense
    def dense(history,arms):
        fixed = dict(mean=arms['broad']['mean'],P=(4*np.eye(24)).tolist())
        return original(history,dict(arms,broad=fixed))
    with (patch.object(panel,'forecast',height.forecast),patch.object(panel.continuous,'dense',dense),
          patch.object(run.prior.panel.camera_carry.start,'infer',run.prior.panel.extended.infer)):
        result = prior.replay(g,run,ROLES,span.check)
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='measured']
    raw = sim.play.read(run.path(g))
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        assert all(rows[0][f]==ref[0][f] for f in ('prefix','x','warm','idle','cue'))
        for t,u in zip(rows[0]['trace'],ref[0]['trace'],strict=True):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                assert t['readout']['weights']!=u['readout']['weights']
                break
        for r,s in zip(rows,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','angle','mode','offer','level','sign','warm'))
            p = replay.pitch(r)
            assert (p is None)==(r['observed_pitch'] is None)
            if p is not None:
                assert abs(p-r['observed_pitch'])<1.e-8
    return (*result,process_time()-start)


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    archive = json.loads(source.read_text())
    screen = ROOT.parent/'cl1192_body_evidence/results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,screen,Path(height.__file__),
             *map(Path,archive['pins']),*map(Path,json.loads(screen.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    b = 'measured'
    groups[b],waits[b] = archive['groups'][b],archive['waits'][b]
    holds.extend(r for r in archive['holds'] if r['role']==b)
    traces = {(r['role'],r['seed']):r for mod,keys in ((run,ROLES),(run.prior,(b,)))
              for g in range(4) for r in sim.play.read(mod.path(g)) if r['role'] in keys}
    scores = study.summarize(groups,waits,traces)
    contrasts = study.compare('mean',groups,waits,traces,scores)
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
