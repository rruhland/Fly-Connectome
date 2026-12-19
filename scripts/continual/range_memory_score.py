"""CL602. Separate missing wrist detections, view alignment and movement."""
from pathlib import Path
import json
from time import process_time
import numpy as np
from . import range_memory as trial,view_swap as swap
from .range_memory import ROOT,ROLES,panel,wrist,base
from .roll_memory_score import grader,check


def grade(d,s,role,transform):
    def capture(k,make,*args):
        return transform(d['survey'],k,make,*args)
    v = grader.diagnostic(d,s,role,capture)
    r = d['record']
    t = v['motion']
    if t is not None:
        v.update(initial_rates=r['tape']['actions'][t][:5],y_speed=r['history'][t][0][4] if r['history'][t][0] else None)
    first = next((c for c in r['tape']['events'] if c['kind']=='contact'),None)
    if first is not None:
        v['normal'] = first['normal']
    if 'range_trace' in d:
        z = d['range_trace']
        assert [w['mode'] for w in z]==r['views'][1:len(z)+1]
        v['missing'] = [w['tick'] for w in z if w['tick'] and not (w['left'] and w['right'])]
        v['rejected'] = [w['tick'] for w in z if w['outer'] and w['left'] and w['right'] and w['mode']=='outside']
    return v


def improvement(scores,ref):
    delta = [x-y for x,y in zip(scores,ref,strict=True)]
    return dict(delta=delta,net=sum(delta),robust=sum(delta)-max(delta),passed=sum(delta)>max(0,max(delta)))


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),swap.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (trial,swap,panel,wrist,base,panel.job,grader,
                   grader.verify,check,check.audit,wrist.vision))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for k in ('strong','weak',*ROLES):
            if k in ROLES:
                path = ROOT/str(i//2)/f'{k}-{i}.json.gz'
                role,fn = k,trial.transform
            else:
                folder = panel.ROOT if (i<2)==(k=='strong') else swap.ROOT
                path = folder/'0'/f'half-{i}.json.gz'
                role,fn = 'half',panel.job.transform
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            v = grade(d,s,role,fn)
            if k=='strong':
                # Neither method can alter any sample after the first stereo.
                for mode in ROLES:
                    memory = trial.Range(mode)
                    for j,view in enumerate(d['record']['views'][1:]):
                        z = np.ones(3)
                        assert memory.read(j/30,view,z,np.zeros(3)) is z
                    assert not memory.active
            elif k=='weak':
                ref = d
            else:
                cpu += d['cpu']
                assert all(ref[key]==d[key] for key in ('survey','case','profile_sha256','rig','release','condition','twist'))
                v.update(grader.verify.contrast(d,ref))
                r = d['record']
                assert r['history'][0][:2]==ref['record']['history'][0][:2]
                assert all(w['tick']<v['motion'] for w in d['range_trace'] if w['tick']<=6 and w['change_mm'])
            row[k] = v
        print(i,[(k,v['flights'],v.get('action'),v.get('missing'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
        rows.append(row)
    scores = {k:[r[k]['flights'] for r in rows] for k in rows[0]}
    summary = {k:improvement(scores[k],scores['weak']) for k in ROLES}
    for k in ROLES:
        summary[k]['passed'] &= sum(x>=3 for x in scores[k])>=3
    vs_simple = improvement(scores['estimate'],scores['project'])
    result = dict(rows=rows,scores=scores,summary=summary,vs_simple=vs_simple,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files})
    print(scores,summary,vs_simple,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
