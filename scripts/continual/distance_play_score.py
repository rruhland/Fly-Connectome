"""CL1201. Recompute every setup and joint prediction, compare CL1199 controls."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import distance_play as run,frame_play_score as earlier
from .distance_play import ROOT,ROLES
from .frame_play_score import panel,sim,base,study,height


def verify(g):
    start = process_time()
    with (patch.multiple(earlier,run=run,ROLES=ROLES),
          patch.multiple(run,create=True,**{k:getattr(run.prior,k) for k in
                                         ('camera_carry','player','changing_clock','HEIGHTS')})):
        result = earlier.verify(g)
    reference = sim.play.read(run.prior.path(g))
    raw = sim.play.read(run.path(g))
    for k,b in (('fit','guided'),('startup','startup')):
        rows = [r for r in raw if r['role']==k]
        old = [r for r in reference if r['role']==b]
        a = rows[0]['framing']
        assert a['before']==old[0]['framing']['guide']
        amount = a['guide']['back_mm'] or 0.
        assert .88*amount<=a['back']<=1.12*amount
        assert all(rows[0][f]==old[0][f] for f in ('warm','idle','wrist_marks','wrist_ms'))
        for r,s in zip(rows,old,strict=True):
            assert all(r[f]==s[f] for f in ('seed','sign','angle','mode','level','release_z','offer'))
            if not a['back'] and a['applied']==s['framing']['applied']:
                assert all(r[f]==s[f] for f in ('contacts','trace','detections','prefix'))
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    sources = [ROOT.parent/p/'results.json' for p in ('cl1199_frame_play','cl1200_frame_fit')]
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',*sources,*[run.path(g) for g in range(4)]}
    for src in sources:
        files.update(map(Path,json.loads(src.read_text())['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    archive = json.loads(sources[0].read_text())
    refs = ('guided','original','fixed')
    for k in refs:
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
    holds.extend(r for r in archive['holds'] if r['role'] in refs)
    traces = {(r['role'],r['seed']):r for mod,keys in ((run,ROLES),(run.prior,refs))
              for g in range(4) for r in sim.play.read(mod.path(g)) if r['role'] in keys}
    scores = study.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['framing'] = [dict(r['framing'],side_ms=r['delay_ms'],wrist_ms=r['wrist_ms'])
                                for r in rows if not r['offer']]
        scores[k]['missing_edges'] = [r['seed'] for r in rows if r['visibility'][9]['valid']!=[True,True]]
        scores[k]['height'] = height.summarize([height.describe(r) for r in rows])
        assert scores[k]['height']['active']==scores[k]['all']['second']
        if k in refs:
            assert scores[k]['all']==archive['statistics'][k]['all']
    contrasts = study.compare('fit',groups,waits,traces,scores)
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
