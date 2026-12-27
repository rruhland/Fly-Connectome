"""CL1646. Fixed chronological receipts, no motor calls."""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from time import process_time

from . import receipt_cadence as clock, velocity_return_score as archive

ROOT = Path('artifacts/cl1646_receipt_cadence')
FLICKER = Path('artifacts/cl1642_flicker_play')
CHANGES = ('same','faster_repeat','permuted','lag')


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def classify(next_read):
    if next_read is None:
        return 'censored'
    if not next_read['frames']:
        return 'empty'
    return 'useful' if next_read['point'] else 'missing'


def chronological(session,prefix,packets):
    """The score for the preceding read cannot affect the timing learner."""
    session.start(prefix)
    prior = None
    events = []
    for i,packet in enumerate(packets):
        p = session.read(packet['read'],packet['frames'])
        if prior is not None:
            events.append(dict(prior,outcome=classify(packet)))
        prior = None if p is None else dict(p,index=i,pair=packet['pair'])
    if prior is not None:
        events.append(dict(prior,outcome='censored'))
    return events


def desk(pins,old):
    def csv_data(name):
        raw = subprocess.check_output(['git','show',name])
        assert sha256(raw).hexdigest() == pins[name]
        return list(csv.DictReader(raw.decode().splitlines()))

    optical = csv_data(archive.DESK)
    reads = csv_data(archive.DESK.replace('optical.csv','readings.csv'))
    trials = []
    session = clock.Session()
    for k in range(51,59):
        frames = [f for f in optical if int(f['id']) == k]
        records = archive.desk_reads([r for r in reads if int(r['id']) == k],frames)
        assert records == old[str(k)]
        by_time = defaultdict(list)
        prefix = []
        for f in frames:
            now,t = float(f['read_ms']),float(f['frame_ms'])
            if now < 0:
                prefix.append(t)
            else:
                by_time[now].append(t)
        packets = [dict(r,frames=by_time[r['read']]) for r in records]
        events = chronological(session,prefix,packets)
        trials.append(dict(id=k,events=events,initial=len(prefix),learned=asdict(session.carry)))
    return trials


def packets(r):
    detections = iter(r['detections'])
    for t in r['trace']:
        obs = t['obs']
        d = [next(detections) for _ in obs['samples']]
        assert all(v['gate']['read']==obs['now'] for v in d)
        stamps = [v['gate']['stamp'] for v in d]
        assert stamps == [f[0] for f in obs['frames']]
        pair = archive.model.classify(obs['now'],d) == 'pair'
        if 'pairNow' in obs:
            assert pair == obs['pairNow']
        yield dict(read=obs['now']*1000,frames=[s*1000 for s in stamps],
                   pair=pair,point=any(obs['samples']))
    assert next(detections,None) is None


def simulation(old,files):
    known = {(r['panel'],r['group'],r['seed']):r for r in old}
    trials = []
    for panel,prefix in [*archive.PANELS.items(),('flicker',None)]:
        for g in range(4):
            path = Path('artifacts')/f'{prefix}{g}.json.gz' if prefix else FLICKER/f'paired-{g}.json.gz'
            files.append(path)
            session = clock.Session()
            for r in read(path):
                events = chronological(session,[],packets(r))
                by_index = {e['index']:e for e in events}
                audit = archive.model.audit(r)
                if prefix:
                    assert dict(audit,panel=panel,group=g) == known.pop((panel,g,r['seed']))
                records = []
                for event in audit['events']:
                    if event['kind'] != 'pair' or (not prefix and event['stress']):
                        continue
                    p = by_index[event['index']]
                    label = {'recovery':'useful','empty':'empty','censored':'censored',
                             'no_ball':'missing','no_velocity':'missing'}[event['outcome']]
                    assert p['pair'] and p['outcome']==label
                    records.append(dict(p,stress=event['stress'],large=event['large'],
                                        seed=r['seed'],peak=event['peak']))
                trials.append(dict(panel=panel,group=g,seed=r['seed'],offer=r['offer'],
                                  decisions=records,learned=asdict(session.carry)))
    assert not known
    return trials


def synthetic(offset,change):
    """Same initial phase and 120 inter-frame intervals per attempt."""
    spacing = 8 if change=='faster_repeat' else 12
    intervals = [48. if j % spacing == 0 else 32. for j in range(1,121)]
    if change=='permuted':
        random.Random(164600+offset).shuffle(intervals)
    stamps = [offset*clock.PERIOD/8]
    for interval in intervals:
        stamps.append(stamps[-1]+interval)
    lag = 12. if change=='lag' else 5.
    cursor = i = 0
    while cursor < len(stamps):
        now = i*clock.PERIOD
        batch = []
        while cursor < len(stamps) and stamps[cursor]+lag <= now:
            batch.append(stamps[cursor])
            cursor += 1
        yield dict(read=now,frames=batch,point=bool(batch),pair=None)
        i += 1


def changes():
    trials = []
    for offset in range(8):
        session = clock.Session()
        events = chronological(session,[],synthetic(offset,'same'))
        trials.append(dict(change='initial',offset=offset,events=events,learned=asdict(session.carry)))
        for change in CHANGES:
            replay = clock.Session()
            replay.carry = clock.Evidence(**asdict(session.carry))
            events = chronological(replay,[],synthetic(offset,change))
            trials.append(dict(change=change,offset=offset,events=events,learned=asdict(replay.carry)))
    return trials


def stats(rows):
    total = Counter(r['outcome'] for r in rows)
    out = {}
    for mode in clock.MODES:
        got = Counter(r['outcome'] for r in rows if r[mode])
        out[mode] = dict(useful=got['useful'],lost=total['useful']-got['useful'],
                         empty=got['empty'],missing=got['missing'],wrong=got['empty']+got['missing'],
                         new_empty_vs_long=sum(r['outcome']=='empty' and r[mode] and not r['long']
                                               for r in rows))
    return dict(n=len(rows),censored=total['censored'],regular=sum(r['regular'] for r in rows),
                early=sum(r['early'] for r in rows),inconsistent=sum(r['contradiction'] for r in rows),
                scores=out)


def windows(events):
    return dict(all=stats(events),first_ten=stats([e for e in events if e['seen']<=10]),
                later=stats([e for e in events if e['seen']>10]))


def summarize(data):
    report = {}
    for section,ids in (('desk_first',range(51,55)),('desk_later',range(55,59))):
        rows = [e for r in data['desk'] if r['id'] in ids for e in r['events']]
        report[section] = windows(rows)
        report[section+'_pair'] = windows([e for e in rows if e['pair']])
    for section in ('initial',*CHANGES):
        report[section] = windows([e for r in data['changes'] if r['change']==section
                                   for e in r['events']])
    for key,condition in (('natural',False),('masked',True),('flicker',None)):
        candidate = [e for r in data['sim'] if (r['panel']=='flicker')==(condition is None)
                     for e in r['decisions'] if e['stress']==bool(condition)]
        report[key] = windows(candidate)
        report[key+'_large'] = windows([e for e in candidate if e['large']])
    return report


def compute():
    source = archive.ROOT/'results.json.gz'
    original = read(source)
    pins = original['pins'].copy()
    for name,h in pins.items():
        if ':' not in name:
            assert sha256(Path(name).read_bytes()).hexdigest() == h
    files = [source, ROOT/'PROTOCOL.md', Path(__file__), Path(clock.__file__),
             Path(archive.__file__), FLICKER/'PROTOCOL.md']
    data = dict(desk=desk(pins,original['desk']['records']),sim=simulation(original['rows'],files),
                changes=changes())
    pins.update({str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
                 for f in files})
    return data,pins


def main():
    data,pins = compute()
    log = ROOT/'forecasts.json.gz'
    report = ROOT/'results.json'
    if log.exists():
        assert read(log) == data
    else:
        raw = json.dumps(data,allow_nan=False,separators=(',',':')).encode()
        with log.open('xb') as f:
            f.write(gzip.compress(raw,mtime=0))
    pins[str(log)] = sha256(log.read_bytes()).hexdigest()
    stats = summarize(data)
    if report.exists():
        old = json.loads(report.read_bytes())
        assert old['stats']==stats and old['pins']==pins
    else:
        with report.open('x') as f:
            json.dump(dict(stats=stats,pins=pins,cpu=process_time()),f,allow_nan=False,
                      separators=(',',':'))
            f.write('\n')
    for k,block in stats.items():
        print(k,[(v['useful'],v['empty'],v['missing']) for v in block['all']['scores'].values()])
    print('CPU',process_time())


if __name__ == '__main__':
    main()
