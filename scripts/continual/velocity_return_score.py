"""CL1641. Published Desk point proxy and exact simulation velocity audit."""
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

from . import velocity_return as model
from .desk_landmarks import DESK

ROOT = Path('artifacts/cl1641_velocity_return')
PANELS = {
    'free':'cl1410_free_drop/vision/local/part-',
    'original':'cl1442_renew_motion/cl1420/vision/local/part-',
    'lively':'cl1442_renew_motion/cl1434/vision/local/part-',
    'inward':'cl1508_release_learning/online-',
    'uniform':'cl1530_stopping_play/uniform-instant-',
    'locked':'cl1530_stopping_play/locked-instant-',
    'constant':'cl1555_flight_switch/constant-zero-',
    'combined':'cl1555_flight_switch/both-zero-',
}


def desk_reads(reads,frames):
    """Reading times are in ms. Multiple frames can belong to one exchange."""
    packets = defaultdict(list)
    for f in frames:
        t = float(f['read_ms'])
        if float(f['frame_ms']) > t:
            raise ValueError('Future frame')
        if t >= 0:
            packets[t].append(f)
    times = [float(t['read_ms']) for t in reads]
    assert times == sorted(set(times)) and set(packets) <= set(times)
    history = []
    for now in times:
        batch = packets[now]
        if not batch:
            history.append(dict(read=now,point=False,pair=False,retained=None,frames=0))
            continue
        v = batch[-1]
        assert all(a['retained'] == v['retained'] for a in batch)
        assert max(float(a['frame_ms']) for a in batch) == float(v['frame_ms'])
        pair = bool(v['ball_radius_ratio'] and v['face']=='1' and v['wrist']=='1'
                    and now-float(v['frame_ms']) <= 68)
        history.append(dict(read=now,point=any(x['point']=='1' for x in batch),
                            pair=pair,retained=v['retained']=='1',frames=len(batch)))
    return history


def proxy(segments):
    stats = {}
    for mode in ('all','not_retained','previous_missing'):
        events = []
        for ident,rows in segments.items():
            for i,v in enumerate(rows):
                if not v['pair']:
                    continue
                if mode == 'not_retained' and v['retained']:
                    continue
                if mode == 'previous_missing' and (not i or rows[i-1]['point']):
                    continue
                nxt = rows[i+1] if i+1 < len(rows) else None
                outcome = ('censored' if nxt is None else 'empty' if not nxt['frames']
                           else 'point' if nxt['point'] else 'missing')
                events.append(dict(id=ident,read=v['read'],outcome=outcome,
                              gap=None if nxt is None else nxt['read']-v['read']))
        stats[mode] = dict(counts=dict(Counter(e['outcome'] for e in events)),events=events)
    return stats


def desk(pins):
    def load(key):
        opaque = subprocess.check_output(['git','show',key])
        pins[key] = sha256(opaque).hexdigest()
        return list(csv.DictReader(opaque.decode().splitlines()))
    frames = load(DESK)
    reads = load(DESK.replace('optical.csv','readings.csv'))
    segments = {str(k):desk_reads([r for r in reads if int(r['id'])==k],
                                [r for r in frames if int(r['id'])==k]) for k in range(51,59)}
    assert sum(len(rows) for rows in segments.values()) == 205
    return dict(records=segments,proxy=proxy(segments))


def summary(rows):
    result = dict(histories=len(rows),holds=sum(r['hold'] for r in rows),
                  active=sum(bool(r['active']) for r in rows), decisions=sum(r['active'] for r in rows))
    for key,stress in [('observed',False),('interrupted',True)]:
        result[key] = {k:model.stats(subset,stress,large)
                       for k,subset,large in (('all',rows,False),('large',rows,True),
                           ('first',[r for r in rows if r['offer']==0],False),
                           ('later',[r for r in rows if r['offer']!=0],False))}
    return result


def compute():
    base = Path('scripts/continual')
    files = [Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',*(base/p for p in (
              'paired_position.py','camera_brake.cjs','execution_memory.cjs',
              'flexible_desk.py','long_offer.py','desk_landmarks.py'))]
    all_rows = []
    for panel,prefix in PANELS.items():
        for g in range(4):
            path = Path('artifacts')/f'{prefix}{g}.json.gz'
            files.append(path)
            data = json.loads(gzip.decompress(path.read_bytes()))
            group = [dict(panel=panel,group=g,**model.audit(r)) for r in data]
            assert group[0]['offer'] == 0 and group[-1]['hold'] and not group[-1]['active']
            all_rows.extend(group)
    panels = {k:summary([r for r in all_rows if r['panel']==k]) for k in PANELS}
    panels['all'] = summary(all_rows)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    return dict(rows=all_rows,panels=panels,desk=desk(pins),pins=pins)


def main():
    output = compute()
    path = ROOT/'results.json.gz'
    if path.exists():
        old = json.loads(gzip.decompress(path.read_bytes()))
        old.pop('cpu')
        assert old == output
    else:
        output['cpu'] = process_time()
        raw = json.dumps(output,allow_nan=False,separators=(',',':')).encode()
        with path.open('xb') as f:
            f.write(gzip.compress(raw,mtime=0))
    for k,v in output['panels'].items():
        print(k,v['histories'],v['active'],v['decisions'],
              [v[t][s]['pair'] for t in ('observed','interrupted') for s in ('all','large')])
    print('Desk', {k:v['counts'] for k,v in output['desk']['proxy'].items()})
    print('CPU',process_time())


if __name__ == '__main__':
    main()
