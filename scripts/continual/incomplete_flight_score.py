"""CL1322. Verify that the only removed labels had no second visible low."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import incomplete_flight as run,throw_probe_score as checks,landing_bias_score as previous
from .incomplete_flight import ROOT,ROLES
from .landing_bias_score import reference,sim,report,measure


def complete(row):
    return bool(run.panel.lens.sim_landmarks(row['detections']))


def forecast(history,r,model):
    filtered = [a if complete(a) else dict(a,lesson=dict(a['lesson'],adjusted=None)) for a in history]
    return previous.original(filtered,r,model)


def verify(slot):
    run.select(slot//4)
    old = checks.check_lesson
    def replay(row,slope):
        result = old(row,slope)
        run.play.throw.learn(row['detections'],slope)
        return result
    with (patch.object(checks,'check_lesson',replay),patch.multiple(reference,run=run,ROLES=ROLES),
          patch.object(reference.original.height,'forecast',forecast)):
        return reference.verify(slot%4)


def used(rows):
    lessons = []
    for i,r in enumerate(rows):
        j = r['cue']['source']
        if j is not None and not complete(rows[j]):
            assert j<i and rows[j]['lesson']['adjusted'] is not None
            lessons.append(dict(at=i,seed=r['seed'],source=rows[j]['seed'],contacts=len(rows[j]['contacts'])))
    return lessons


def main():
    slots = (1,3,5,7)
    with ProcessPoolExecutor(4) as pool:
        values = list(pool.map(verify,slots))
    start = process_time()
    groups,waits,holds,details,cpu = report.earlier.panel.panel.collect(values,ROLES)
    files = {Path(__file__),Path(run.__file__),Path(checks.__file__),Path(previous.__file__),ROOT/'PROTOCOL.md'}
    groups['full'],waits['full'] = [],[]
    histories,traces,initial = [],{},[]
    for k in (0,1):
        run.select(k)
        source = run.study.ROOT/'results.json'
        prior = json.loads(source.read_text())
        files.add(source)
        files.update(map(Path,prior['pins']))
        for g in range(4):
            rows = [r for r in sim.play.read(run.study.path(g)) if r['role']==run.source]
            uses = used(rows)
            assert bool(uses)==(4*k+g in slots)
            histories.append(dict(source=run.source,group=g,uses=uses))
            if not uses:
                continue
            files.add(run.path(g))
            masked = sim.play.read(run.path(g))
            assert not used(masked)
            at = uses[0]['at']
            initial.append(rows[at]['seed'])
            for i,(a,b) in enumerate(zip(rows,masked,strict=True)):
                assert a['seed']==b['seed']
                if i<at:
                    assert all(a[f]==b[f] for f in ('prefix','detections','trace','contacts','lesson','cue'))
                if i==at:
                    assert a['x']==b['x'] and a['cue']!=b['cue']
                    assert a['prefix']['origin']!=b['prefix']['origin']
                traces['full',a['seed']] = a
                traces['masked',b['seed']] = b
            for key,dest in [('groups',groups),('waits',waits)]:
                ids = {r['seed'] for r in rows}
                dest['full'].extend(dict(r,role='full') for r in prior[key][run.source] if r['seed'] in ids)
    summary = {}
    for name,rows in groups.items():
        assert len(rows)==32 and len(waits[name])==4
        sets = dict(all=rows,first=[r for r in rows if r['seed'] in initial],
                    restore=[r for r in rows if r['offer'] in (6,7)])
        for j in range(4):
            sets[str(j)] = rows[8*j:8*j+8]
        summary[name] = {key:measure(group,traces,name) for key,group in sets.items()}
        for label,m in summary[name].items():
            print(name,label,m['hits'],m['second'],m['pair'],m['two'],m['three'],round(m['mean_abs_vy'],4))
    contrast = report.earlier.study.prior.audit.matched.contrast('full','masked',groups,traces,waits)
    print(contrast['flags'],contrast['new_misses'])
    print([(r['seed'],r['active']) for r in contrast['changes']['records'] if r['active']])
    d = dict(details=details,groups=groups,waits=waits,holds=holds,summary=summary,histories=histories,
             initial=initial,contrast=contrast,cpu=process_time()-start+cpu,pins={
                 str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
