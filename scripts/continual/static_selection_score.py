"""CL635. Verify paired wrist contribution and behavioral changes."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import static_selection as job, drop_components_score as audit, drop_components_timing as clock
from .static_selection import ROOT,SCREEN,worker,digest,trial,prior
from .drop_components_score import check,grader,readings,margin,source


def outcome(rows):
    deltas = [v['pitched']['flights']-v['original']['flights'] for v in rows]
    heights = [sum(d for v,d in zip(rows,deltas) if v['case']%2==k) for k in range(2)]
    paired = [v['pitched']['early']['early_stereo'] for v in rows]
    return dict(deltas=deltas,heights=heights,stereo=paired,
                passed=bool(rows) and all(paired) and min(deltas)>=-2 and min(heights)>=0)


def report():
    from . import achieved_drop as base
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',SCREEN,job.fit.FIT,source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,job.fit,prior,trial,audit,clock,clock.first_stereo,
        source,source.split,grader,grader.verify,check,check.audit,grader.study,grader.study.snapshot,
        base,base.response,margin,source.job,grader.study.interface))
    screen = worker._read(SCREEN)
    assert all(digest(k)==v for k,v in screen['pins'].items())
    with np.load(source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    rows,cpu = [],screen['cpu']
    for i in range(4):
        tests = screen['reports'][i//2]
        assert tests['allowed']==job.allowed(tests['rows'])
        if not tests['allowed']:
            assert not any(ROOT.glob(f'*/half-{i}.json.gz'))
            continue
        row = dict(case=i)
        tag,roll,settings = prior.condition(i)
        still_path = prior.ROOT/f'aligned-{i}.json.gz'
        files.add(still_path)
        still,_ = check.audit.load(still_path)
        contact = next(e['time'] for e in still['record']['tape']['events'] if e['kind']=='contact')
        for key in ('original','pitched'):
            path = ROOT/key/f'half-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']=='half' and (d['rig'],d['twist'])==(tag,roll)
            assert d['profile_sha256']==still['profile_sha256']
            assert d['release']==[list(v) for v in settings[0]] and d['condition']==list(settings[1])
            cpu += d['cpu']
            def capture(k,make,*args):
                return trial.transform(d['survey'],k,make,base,factor)
            v = grader.diagnostic(d,s,'half',capture)
            row[key] = v
            v['early'] = clock.early(d['record'],v['motion'])
            if key=='original':
                ref = d
                if i<2:
                    path = prior.ROOT/f'half-{i}.json.gz'
                    files.add(path)
                    expected,_ = check.audit.load(path)
                    assert d['record']['tape']==expected['record']['tape']
                    check.audit.inputs(expected,d)
            else:
                assert all(ref[k]==d[k] for k in ('case','survey','release_index'))
                v.update(grader.verify.contrast(d,ref))
                first = v['action']
                n = min(len(x['record']['history']) for x in (ref,d)) if first is None else first+1
                assert [r[1] for r in d['record']['history'][:n]]==[r[1] for r in ref['record']['history'][:n]]
            if v['before_contact']:
                a,b = readings(d),readings(still)
                limit = min(len(a),len(b))
                v['timing'] = margin.timing(a[:limit],b[:limit],source.job.clock(v['motion']),
                                            int(min(contact,v['first_contact_s'])*1.e9))
        rows.append(row)
        print(i,[(row[k]['early'],row[k]['flights']) for k in ('original','pitched')])
    result = outcome(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cpu=cpu+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
