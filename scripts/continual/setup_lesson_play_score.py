"""CL1514. Audit shared host stamps and score conditional active releases."""
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median
from time import process_time

from . import motion_quality as motion, setup_lesson_play as play

ROOT = play.ROOT
MODES = ('locked', 'uniform')


def powered(contacts):
    n = 0
    for c in contacts[1:]:
        if c['speed']<=.05 or c['rise']<.045:
            break
        n += 1
    return n


def verify(row, receipts, mode):
    previous = None
    for d, (stamp, shift, opening, closing) in zip(row['detections'], receipts, strict=True):
        assert opening <= closing <= stamp == d['gate']['stamp'] <= d['gate']['read']
        assert abs(shift) <= .007681
        if mode == 'locked':
            assert shift == 0.
        if previous is not None:
            a,u,b,c = previous
            assert min(abs(stamp-a-dt) for dt in (.032,.048)) < 1e-9
            expected = stamp-a if mode == 'locked' else .03328
            assert isclose(opening-b,expected,abs_tol=1e-9)
            assert isclose(closing-c,expected,abs_tol=1e-9)
        previous = stamp,shift,opening,closing


def assess(row):
    trace = row['trace']
    active = next((t['i'] for t in trace if t['started']), None)
    stop = next((t['i'] for t in trace if t['stopped']), None)
    contacts = row['contacts']
    result = dict(active=active, stop=stop, powered=powered(contacts), contacts=contacts,
                  frames=len(row['detections']), end=row['end'])
    for name in ('issued','measured'):
        metrics = motion.score([t['i']/30 for t in trace], [t[name] for t in trace],motion.AXES)
        result[name] = metrics['arm']
    return result


def match(a, b):
    assert a['seed']==b['seed'] and a['level']==b['level'] and a['offer']==b['offer']
    schedule = lambda d: (d['gate']['stamp'],d['gate']['read'])
    common = list(zip(a['detections'],b['detections']))
    assert all(schedule(x)==schedule(y) for x,y in common)
    steps = list(zip(a['trace'],b['trace'],strict=True))
    if a['offer']==0:
        assert a['prefix']==b['prefix'] and a['local_body']==b['local_body']
    delta = next((x['i'] for x,y in steps if x['issued']!=y['issued']),None)
    return dict(seed=a['seed'], offer=a['offer'], level=a['level'], shared=len(common), delta=delta,
                locked=assess(a),uniform=assess(b))


def read_active(g):
    manifest = ROOT/f'active-{g}.json'
    log = json.loads(manifest.read_bytes())
    for p,hash_ in log['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==hash_
    cases = {}
    for mode in MODES:
        rows = cases[mode] = json.loads(gzip.decompress(play.path(g,mode).read_bytes()))
        for row, receipts in zip(rows, log['receipts'][mode],strict=True):
            verify(row, receipts, mode)
    return [match(*pair) for pair in zip(*cases.values(),strict=True)]


def summarize(rows):
    releases = [r for r in rows if r['level'] is not None]
    stats = {}
    for mode in MODES:
        played = [r[mode] for r in releases]
        def motion_report(key):
            return dict(turns=sum(x[key]['reversals'] for x in played),
                        speed=median(x[key]['speed'] for x in played if x[key]['speed']),
                        normalized_jerk=median(x[key]['jerk_per_speed'] for x in played if x[key]['jerk_per_speed']))
        stats[mode] = dict(active=sum(x['active'] is not None for x in played),
                           held_activation=sum(r[mode]['active'] is not None for r in rows if r['level'] is None),
                           offers=[sum(r[mode]['powered'] for r in releases if r['offer']==j) for j in (0,1)],
                           runs=[x['powered'] for x in played],
                           issued=motion_report('issued'),measured=motion_report('measured'))
    gains = [r['uniform']['powered']-r['locked']['powered'] for r in releases]
    return dict(stats, saved=sum(max(g,0) for g in gains), displaced=sum(max(-g,0) for g in gains),
                different=sum(r['delta'] is not None for r in releases),
                shared=sum(r['shared'] for r in rows))


def main():
    start = process_time()
    rows = []
    for i in range(4):
        if not (ROOT/f'active-{i}.json').exists():
            break
        rows.extend(read_active(i))
    if not rows:
        raise ValueError('No active plays')
    result = dict(rows=rows,summary=summarize(rows))
    out = ROOT/'active.json'
    code = json.dumps(result,sort_keys=True,allow_nan=False)+'\n'
    if out.exists():
        assert out.read_text()==code
    else:
        with out.open('x') as f:
            f.write(code)
    print(result['summary'])
    for r in rows:
        print(r['seed'],r['delta'],r['shared'],[(r[k]['active'],r[k]['stop'],r[k]['powered']) for k in MODES])
    print('CPU',round(process_time()-start,4))


if __name__=='__main__':
    main()
