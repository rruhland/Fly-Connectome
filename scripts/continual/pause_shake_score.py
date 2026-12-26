"""CL1628. Grade first indications. Paired times are descriptive co-occurrence only."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .pause_shake_images import archive,verify,clean,ROOT,SETTINGS

ROLES = ('ready','research','full','both','co_occurrence')
CONDITIONS = ('shake','stationary','shake_registered','stationary_registered')



def decode(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def later(a,b):
    return None if a is None or b is None else max(a,b)


def stale(r,a,b):
    """An intervening new research lock invalidates any pairing of these indications."""
    if a is None or b is None:
        return None
    return any(row['lock'] and min(a,b)<row['gate']['read']<=max(a,b) for row in r['history'])


def measurements(condition):
    r = condition['raw']
    assert len(r['features'])==len(condition['offsets'])==len(condition['registered'])
    for a,b,e in zip(r['features'],condition['registered'],condition['offsets'],strict=True):
        assert a['stamp']==b['stamp']==e['stamp'] and a['read']==b['read']
        if e['shift'] is not None:
            assert e['agree']>=3 or a is r['features'][0]
    for registered in (False,True):
        row = dict(r,features=condition['registered']) if registered else r
        graded = verify.grade(row)
        t = graded['times']
        assert (t['ready'],t['research'])==(r['ready'],r['research'])
        t['co_occurrence'] = later(t['both'],t['research'])
        assert t['co_occurrence']==t.pop('checked_intersection')
        yield dict(times={k:t[k] for k in ROLES},source=graded.get('source'),
                   stale=stale(r,t['both'],t['research']),
                   ready_stale=stale(r,t['ready'],t['research']),
                   grade={k:archive.timing.score.grade(row,t[k]) for k in ROLES})


def counts(records,condition,role):
    d = Counter(r[condition]['grade'][role] for r in records)
    lead = [1000*(r['deadline']-r[condition]['times'][role]) for r in records
            if r[condition]['grade'][role]=='timely']
    return dict(n=len(records),timely=d['timely'],late=d['late'],wrong=d['false'],silent=d['silent'],
                median_ms=float(np.median(lead)) if lead else None)


def changes(records,prior,current,role):
    def cases(target,other,category):
        return [[r['seed'],r['kind']] for r in records if r[target]['grade'][role]==category
                and r[other]['grade'][role]!=category]
    return dict(gained=cases(current,prior,'timely'),lost=cases(prior,current,'timely'),
                added_false=cases(current,prior,'false'),removed_false=cases(prior,current,'false'))


def precision(probes,shaken):
    # Grading only. The observer never sees the imposed motion or frame phase.
    errors,unchanged,missing = [],0,0
    for entry in probes:
        stamp = entry['stamp']
        if entry['shift'] is None:
            missing += 1
            continue
        true = [3*np.sin(25*stamp),1.5*np.sin(19*stamp)] if shaken and stamp>0 else [0.,0.]
        errors.append(float(np.linalg.norm(np.subtract(entry['shift'],true))))
        unchanged += entry['shift']==[0.,0.]
    return dict(n=len(probes),missing=missing,identical=unchanged,
                error_px=np.quantile(errors,[.5,.95,1.]).tolist() if errors else [])


def report(panels):
    records = []
    offsets = {k:[] for k in SETTINGS}
    for pair in panels:
        r = pair['shake']['raw']
        m = dict(seed=r['seed'],kind=r['kind'],deadline=r['deadline'],release=r['release'])
        for key in SETTINGS:
            m[key],m[key+'_registered'] = measurements(pair[key])
            offsets[key].extend(pair[key]['offsets'])
        records.append(m)
    shifts = {key:precision([e for e in values if e['stamp']>0],key=='shake')
              for key,values in offsets.items()}
    summaries = {c:{k:counts(records,c,k) for k in ROLES} for c in CONDITIONS}
    kinds = {c:{kind:counts([r for r in records if r['kind']==kind],c,'both')
                for kind in archive.KINDS} for c in CONDITIONS}
    comparisons = {c:{role:changes(records,baseline,c,role) for role in ROLES}
                   for c,baseline in [('stationary','shake'),('shake_registered','shake'),
                                      ('stationary_registered','stationary')]}
    return dict(records=records,offsets=shifts,counts=summaries,kinds=kinds,changes=comparisons,
                paired_frames=sum(p['cached'] for p in panels))


def main():
    inputs = [Path(__file__)]
    extra = ROOT/'completion.json.gz'
    inputs.append(extra)
    completion = decode(extra)
    for name,digest in completion['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
    panels = []
    costs = []
    for g in range(4,8):
        file = ROOT/f'room-{g}.json.gz'
        inputs.append(file)
        data = decode(file)
        old = decode(archive.ROOT/f'room-{g}.json.gz')
        for name,digest in data['pins'].items():
            if ':' not in name:
                assert sha256(Path(name).read_bytes()).hexdigest()==digest,name
        costs.append(data['cpu'])
        selected = data['rows']+[v for v in completion['rows'] if v['shake']['raw']['seed']==162600+g]
        assert [r['shake']['raw']['kind'] for r in selected]==list(archive.KINDS[:len(selected)])
        for k,r in enumerate(selected):
            assert r['shake']['raw']==clean(old['rows'][k])
            assert r['stationary']['raw']['prefix']==r['shake']['raw']['prefix']
        panels.extend(selected)
    costs.append(completion['cpu'])
    out = report(panels)
    out.update(cpu=costs,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                               for p in inputs})
    target = ROOT/'results.json'
    if target.exists():
        assert out==json.loads(target.read_bytes())
    else:
        with target.open('x') as f:
            json.dump(out,f,allow_nan=False,separators=(',',':'))
            f.write('\n')
    print(json.dumps(out['counts'],indent=2))
    print(out['offsets'],out['cpu'])


if __name__=='__main__':
    main()
