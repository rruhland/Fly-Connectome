"""CL1197. Verify the complete replay against unchanged and hand-adjusted offers."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import side_aim as run,hand_prompt_score as original
from .side_aim import ROOT,ROLES
from .hand_prompt_score import panel,prior,sim,base,study,height


def verify(g):
    start = process_time()
    with (patch.object(panel,'forecast',height.forecast),
          patch.object(run.prior.prior.panel.camera_carry.start,'infer',run.prior.prior.panel.extended.infer)):
        result = prior.replay(g,run,ROLES,original.check)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='unassisted']
    assert raw[0]['warm']==ref[0]['warm'] and raw[0]['idle']==ref[0]['idle']
    assert raw[0]['x']['views']!=ref[0]['x']['views']
    # delay_ms is inferred from the new view, separate from the sensor clock.
    clock = run.prior.prior.panel.changing_clock.clock
    for rows in (raw,ref):
        q = [t['encoder'] for t in rows[0]['warm']]
        expected = clock.prior.infer(clock.coordinates(q),rows[0]['calibration'])
        assert all(r['delay_ms']==expected for r in rows)
    for r,s in zip(raw,ref,strict=True):
        original.verify_row(r,g,None)
        assert all(r[k]==s[k] for k in ('seed','offer','angle','mode','level','sign','release_z',
                                        'wrist_ms','warm','preview','changed'))
    return (*result,process_time()-start)


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,*map(Path,archive['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    # The new player is unassisted. Rename the two archived references.
    refs = {'original':'unassisted','cue':'cue'}
    for k,b in refs.items():
        groups[k] = [dict(r,role=k) for r in archive['groups'][b]]
        waits[k] = [dict(r,role=k) for r in archive['waits'][b]]
        holds.extend(dict(r,role=k) for r in archive['holds'] if r['role']==b)
    traces = {('unassisted',r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for g in range(4):
        for r in sim.play.read(run.prior.path(g)):
            for k,b in refs.items():
                if r['role']==b:
                    traces[k,r['seed']] = dict(r,role=k)
    scores = study.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['coverage'] = original.acquisition(rows+[traces[k,r['seed']] for r in waits[k]])
        scores[k]['height'] = height.summarize([height.describe(r) for r in rows])
        assert scores[k]['height']['active']==scores[k]['all']['second']
        if k in refs:
            assert scores[k]['all']==archive['statistics'][refs[k]]['all']
    contrasts = study.compare('unassisted',groups,waits,traces,scores)
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
