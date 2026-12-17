"""CL391. Reissue and score partial observations separately from calibration."""
from pathlib import Path
import numpy as np
from . import probe_recall_trials as job,optical_servo_score as timing
from .probe_recall_trials import ROOT,ROLES,archive,trial,digest,_read,_write


def summarize(rows):
    def measure(k):
        def pair(b):
            def affected(positive):
                return [r['id'] for r in rows if bool(r['results'][k]['side'])==positive
                        and bool(r['results'][b]['side'])!=positive]
            return dict(saved=affected(True),lost=affected(False))
        return dict(n=len(rows),legal=sum(bool(r['results'][k]['side']) for r in rows),
               stable=sum(r['results'][k]['stable'] for r in rows),short=pair('short'),
               empty=pair('empty'),omit=pair('omit'),near=pair('near'))
    return {k:measure(k) for k in ROLES}


def subsets(rows):
    revisit = [r for r in rows if not r['full'] and r['setting'] and r['seen']]
    # The immediate short movement after a full write may be in the same
    # two-launch block. Also break out a return after intervening settings.
    back = [r for i,r in enumerate(rows) if r in revisit and i%4!=1]
    return dict(all=rows,revisit=revisit,after_switch=back,
        one=[r for r in revisit if r['seen']==1],first=revisit[:1],first_back=back[:1],
        unknown=[r for r in rows if not r['full'] and r['setting'] and not r['seen']],
        ordinary=[r for r in rows if not r['setting']],full=[r for r in rows if r['full']])


def assess(panels):
    def ahead(k):
        return all(v['revisit']['soft']['legal']>v['revisit'][k]['legal'] for v in panels)
    stable = sum(v['revisit']['soft']['stable']-v['revisit']['short']['stable'] for v in panels)
    passed = stable>0 and all(ahead(k) for k in ('short','latest','empty')) and all(
          v['ordinary']['soft']['legal']>=v['ordinary']['empty']['legal'] for v in panels)
    return dict(passed=passed,weight=passed and ahead('near') and ahead('pooled'))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    files = {Path(__file__),Path(timing.__file__)}
    cpu = capture = branches = 0
    groups,panels,ns = [],[],[]
    old = set()
    for slot in (0,1):
        data = trial.load(ROOT/f'trial-{slot}.json.gz',files)
        cap = trial.load(ROOT/f'capture-{slot}.json.gz',files)
        reference = trial.load(archive.ROOT/f'trial-{slot}.json.gz',files)
        median = {r['id']:r['groups'][0]['results']['median'] for r in reference['rows']}
        rows = []
        cpu += data['cpu']
        capture += cap['cpu']
        for i,(r,(index,_,src,u,meta),probe) in enumerate(zip(data['rows'],job.cases(arm,slot,files),cap['rows'],strict=True)):
            assert r['id']==src['id']==probe['id'] and r['id'] not in old
            old.add(r['id'])
            assert r['index']==index
            np.testing.assert_array_equal(np.asarray(r['u'])[r['ix']],u)
            g, = r['groups']
            for key in ('history','setting','full','maps','seen'):
                assert g[key]==meta[0][key]
            assert g['results']['ordinary']==median[r['id']]
            assert g['history']==(i+3)//4
            if g['full']:
                assert all(g['maps'][k]==g['maps']['long'] for k in job.agent.ROLES)
            assert all(not probe[k]['violations'] and not probe[k]['clipped'] and probe[k]['drift']<=2
                       for k in ('short','long'))
            branches += r['branches']
            ns.append(g['elapsed'])
            rows.append(dict(g,id=r['id']))
        assert len(rows)==(24,19)[slot]
        groups.append(rows)
        panels.append({k:summarize(v) for k,v in subsets(rows).items()})
    return dict(groups=groups,panels=panels,branches=branches,cpu=cpu,capture=capture,
           **assess(panels),latency=timing.latency(ns),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for g in d['panels']:
        print(' '.join(ROLES))
        for k,summary in g.items():
            print(k,summary['soft']['n'],' '.join(f"{v['legal']}/{v['stable']}" for v in summary.values()))
    print(d['passed'],d['weight'],d['capture'],d['cpu'],d['branches'],d['latency'])
