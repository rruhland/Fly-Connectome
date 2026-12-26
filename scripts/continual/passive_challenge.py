"""CL1226. Challenge the passive estimator on camera marks from full sessions."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median,mean
from time import process_time

from . import passive_view as app,quiet_rebound as old,arc_axis

ROOT = Path('artifacts/cl1226_passive_challenge')
SETS = [('1094_one_setup','carry'),('1096_drifting_desk','carry'),
        ('1124_setup_transfer/old','carry'),('1128_changed_ball','recall'),
        ('1188_release_span','higher'),('1188_release_span','lower'),('1199_frame_play','guided')]


def inspect(row,prior):
    origin = row['prefix']['origin']
    issued = [t['issued'] for t in row['trace']]
    active = any(t['started'] or t['obs']['allowed'] for t in row['trace'])
    if not active:
        assert all(u==origin for u in issued)
    d = row['detections']
    v = app.History().observe((f['ball'],f['face']) for f in d)
    earlier = None if active else old.estimate(d,issued,origin,prior)
    kind = 'active' if active else 'held' if row['level'] is None else 'passive'
    return dict(seed=row['seed'],kind=kind,level=row['level'],peak=v.get('ratio'),
                previous=earlier and earlier['ratio'],issue=v.get('issue'))


def grade(rows):
    def scores(v):
        d = dict(n=len(v))
        for k in ('peak','previous'):
            errors = [abs(r[k]-r['level']) for r in v if r[k] is not None]
            d[k] = dict(n=len(errors),mean=mean(errors) if errors else None,median=median(errors) if errors else None)
        return d
    v = [r for r in rows if r['kind']=='passive']
    d = dict(all=scores(v),both=scores([r for r in v if None not in (r['peak'],r['previous'])]),
             issues=Counter(r['issue'] for r in v if r['issue']))
    for k in ('active','held'):
        sub = [r for r in rows if r['kind']==k]
        d[k] = dict(n=len(sub),accepted=sum(r['peak'] is not None for r in sub))
    return d


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(old.__file__),Path(arc_axis.__file__)}
    for p in [ROOT.parent/'cl1225_passive_view/results.json',next(ROOT.parent.glob('cl1132_*/results.json'))]:
        files.update([p,*map(Path,json.loads(p.read_text())['pins'])])
    rows = []
    prior = arc_axis.prior()
    for group,(name,role) in enumerate(SETS):
        for g in range(4):
            p = ROOT.parent/f'cl{name}/part-{g}.json.gz'
            files.add(p)
            with gzip.open(p) as f:
                rows.extend(dict(inspect(r,prior),group=group,g=g) for r in json.load(f) if r['role']==role)
    first = grade([r for r in rows if r['group']<4])
    assert first['all']['n']==21 and first['all']['previous']['n']==15 and first['held']['n']==16
    second = grade([r for r in rows if r['group']>=4])
    print(first,second)
    d = dict(rows=rows,sets=SETS,original=first,additional=second,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
