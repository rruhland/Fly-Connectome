"""CL1199. Replay new installations and check both learning and framing."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import frame_play as run,release_span_score as height
from .frame_play import ROOT,ROLES
from .release_span_score import panel,span,prior,sim,base,study,replay


def verify(g):
    start = process_time()
    old = panel.continuous.dense
    def dense(history,arms):
        # Here original denotes the camera placement, with continued updates.
        if history[0]['role']=='original':
            history = [dict(r,role='carry') for r in history]
        return old(history,arms)
    with (patch.object(panel,'forecast',height.forecast),patch.object(panel.continuous,'dense',dense),
          patch.object(run.camera_carry.start,'infer',run.player.panel.extended.infer)):
        result = prior.replay(g,run,ROLES,span.check)
    raw = sim.play.read(run.path(g))
    ref = raw[:9]
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        a,b = rows[0],ref[0]
        assert all(a[f]==b[f] for f in ('warm','idle','wrist_marks','wrist_ms'))
        report = a['framing']
        assert report['guide']==b['framing']['guide']
        if k=='startup':
            assert all(a[f]==b[f] for f in ('prefix','cue','calibration','x','framing'))
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert t['readout']['weights']!=u['readout']['weights']
                    break
        if k=='original':
            assert report['applied']==0.
        else:
            target = 5. if k=='fixed' else report['guide']['degrees'] or 0.
            assert abs(report['applied']-target)<=.55
        clock = run.changing_clock.clock
        expected = clock.prior.infer(clock.coordinates([t['encoder'] for t in a['warm']]),a['calibration'])
        for r,s in zip(rows,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','angle','mode','offer','level','sign','warm','release_z'))
            assert r['framing']==report and r['delay_ms']==expected
            assert not r['detections'][0]['gate']['verified'] and not r['visibility'][0]['valid']
            assert r['release_z']==run.HEIGHTS[g][r['offer']]*.001
            p = replay.pitch(r)
            assert (p is None)==(r['observed_pitch'] is None)
            if p is not None:
                assert abs(p-r['observed_pitch'])<1.e-8
    return (*result,process_time()-start)


def main():
    start = process_time()
    sources = [ROOT.parent/p/'results.json' for p in ('cl1197_side_aim','cl1198_frame_space')]
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',*sources,*[run.path(g) for g in range(4)]}
    for src in sources:
        files.update(map(Path,json.loads(src.read_text())['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    scores = study.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['framing'] = [dict(r['framing'],side_ms=r['delay_ms'],wrist_ms=r['wrist_ms'])
                                for r in rows if not r['offer']]
        scores[k]['missing_edges'] = [r['seed'] for r in rows if r['visibility'][9]['valid']!=[True,True]]
        scores[k]['height'] = height.summarize([height.describe(r) for r in rows])
        assert scores[k]['height']['active']==scores[k]['all']['second']
    contrasts = study.compare('guided',groups,waits,traces,scores)
    contrasts['original']['checks']['more_starts'] = scores['guided']['all']['misses']<scores['original']['all']['misses']
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
