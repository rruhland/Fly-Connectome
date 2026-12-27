"""CL1835 retrospective. What reached control, and when did the camera see it?

Contact times and exposure samples are evaluation-only, after scoring finished.
The pinned physical summary cannot supply those times.
"""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import subprocess

from . import descent_span as study
from .return_speed_play import ROOT as EARLIER, path
from .desk_evidence import sources, SOURCE

ROOT = study.ROOT


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def classify(event,record,cost):
    """Classify the rendered exposure, not its delivered timestamp."""
    start = record['contacts'][0]['time']
    x, = [r for r in cost['receipts'][0] if r[0]==event]
    _,_,lower,upper = x
    assert lower<=upper<=event
    kind = 'before' if upper<start else 'after' if lower>start else 'across'
    return dict(start=start,low=lower,high=upper,kind=kind)


def read_effect(q,t,ev):
    j, = [j for j,x in enumerate(t['trace']) if x['obs']['now']==ev['read']]
    s,r = q['trace'][j],t['trace'][j]
    before = t['trace'][j-1]['obs']['now']
    assert s['effect']==r['effect'] and not r['stopped']
    assert s['obs']['now']==ev['read']
    assert before-ev['anchor']<=.12000001
    brake = lambda x:x.get('visionBound') or {}
    if s['stopped']:
        case = 'expiry'
    elif s['issued']!=r['issued']:
        assert s['choice']==r['choice']
        assert brake(s)['adjusted']!=brake(s)['raw'] and brake(r)['adjusted']==brake(r)['raw']
        case = 'brake'
    else:
        case = 'later'
    return dict(case=case,prior=before-ev['anchor'],current=ev['read']-ev['anchor'])


def branches(rows):
    summaries = {}
    for role in ('double','span','current','consistent'):
        scores = []
        for r in rows:
            e = r['event']
            use = role=='span' or (role!='double' and e and r['current']<=.12
                                   and (role=='current' or e['contrast']<0.))
            scores.append(r['span' if use else 'double'])
        summaries[role] = dict(powers=sum(scores),openings=sum(x>0 for x in scores))
    return summaries


def data():
    files = [Path(__file__),ROOT/'results.json.gz']
    def run(p):
        q = p.with_name('cost-'+p.name.replace('.gz',''))
        files.extend((p,q))
        return read(p)[0],read(q)

    rows = []
    for row in read(files[1])['rows']:
        if 'proof' not in row:
            continue
        r = dict(seed=row['seed'],double=row['double']['n'],span=row['span']['n'],event=row['event'])
        rows.append(r)
        if (e:=row['event']) is None:
            continue
        i = row['i']
        relative = Path(row['panel'])/str(i//24)/f'active-{i%24}.json.gz'
        tape,cost = run(ROOT/relative)
        earlier = study.double.ROOT/relative
        files.append(earlier)
        q, = read(earlier)
        r.update(classify(e['time'],tape,cost),**read_effect(q,tape,e))
    one = []
    for g in range(8):
        z = EARLIER/f'check-{g}.json.gz'
        files.append(z)
        for h in read(z)['rows']:
            for e in h['recovery'].get('carry',[]):
                tape,cost = run(path('carry',h['i']))
                one.append(dict(seed=h['seed'],contrast=e['wide'],**classify(e['t'],tape,cost)))
    real,pins = sources()
    for key in ('scripts/bouncing/attempt.py','scripts/continual/bounce_measured.py',
                'scripts/continual/bounce_rebound8.py'):
        obj = SOURCE.split(':')[0]+':'+key
        pins[obj] = sha256(subprocess.check_output(['git','show',obj])).hexdigest()
    large = [a for a in real['optical'] if 0<=float(a['read_ms'])<150
             and float(a['ball_radius_ratio'] or 0)>=1.45]
    flags = dict(total=len(large),point=sum(x['point']=='1' for x in large),
                 retained=sum(x['retained']=='1' for x in large))
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    return dict(rows=rows,one=one,branches=branches(rows),desk=flags,pins=pins)


if __name__=='__main__':
    result = data()
    with (ROOT/'exposures.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    print(result['branches'],result['desk'])
