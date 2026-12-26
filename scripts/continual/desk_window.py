"""CL1443. Compare saved motion timing with public Desk 65 clocks, offline."""
import csv
import gzip
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import process_time

BASE = Path('artifacts/cl1443_desk_window')
SOURCE = Path('artifacts/cl1442_renew_motion')
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91'


def table(now, stamp):
    return stamp is not None and 0 <= now-stamp < 70


def span(xs):
    return [round(v, 3) for v in (min(xs), median(xs), max(xs))] if xs else []


def archived(reads, frames):
    rows = []
    latest = None
    i = 0
    for read in reads:
        now = float(read['read_ms'])
        while i < len(frames) and float(frames[i]['read_ms']) <= now:
            f = frames[i]
            assert float(f['frame_ms']) <= float(f['read_ms'])
            latest = float(f['frame_ms']) if int(f['point']) else None
            i += 1
        delay = sum(float(read[k+'_ms']) for k in ('sense', 'choose', 'convert', 'ack'))
        rows.append(dict(at=now, ok=table(now, latest), ack=now+delay, delay=delay,
                         total=delay+float(read['read_duration_ms']), wrote=int(read['wrote'])))
    return rows


def hardware(pins):
    def load(name):
        path = DESK+':artifacts/real_bouncing/desk65/'+name+'.csv'
        data = subprocess.check_output(['git', 'show', path])
        pins[path] = sha256(data).hexdigest()
        return list(csv.DictReader(data.decode().splitlines()))

    attempts, reads, frames = map(load, ('attempts', 'readings', 'optical'))
    windows, logs, gaps, pooled = {}, {}, [], []
    for a in attempts:
        if a['build'] != '8':
            continue
        key = a['id']
        rows = archived(*([r for r in group if r['id']==key] for group in (reads, frames)))
        assert rows[0]['at']==0
        gaps.extend(b['at']-a['at'] for a,b in zip(rows, rows[1:]))
        pooled.extend(rows)
        windows[key] = rows
        logs[key] = dict(end=a['end'], span_ms=int(a['span_ms']), completed=len(rows),
                         last_ms=rows[-1]['at'], last_ack_ms=round(rows[-1]['ack'],3),
                         no_table_ms=[r['at'] for r in rows if not r['ok']])
    assert len(logs)==8 and len(pooled)==205
    return windows, dict(logs=logs, interval_ms=span(gaps), bad_gaps=sum(not 16<=x<=55 for x in gaps),
                         total_ms=span([r['total'] for r in pooled]),
                         late=sum(r['total']>50 for r in pooled),
                         write_delay_ms=span([r['delay'] for r in pooled if r['wrote']]),
                         delay_ms=span([r['delay'] for r in pooled]))


def powered(contacts):
    for k,h in enumerate(contacts[1:], 2):
        if h['speed']<=.05 or h['rise']<.045:
            break
        yield k,h['time']


def movement(r):
    tr = r['trace']
    start = next((i for i,t in enumerate(tr) if t['started']), None)
    if start is None:
        return None, []
    assert start > 0
    origin = old = tr[start-1]['issued'][1:4]
    begin = tr[start]['obs']['now']
    changes, renew, missing, steps, offsets = [], [], [], [], []
    stamp = None
    last = None
    plateau = 0
    for i,t in enumerate(tr):
        obs = t['obs']
        for sample,(time,_) in zip(obs['samples'],obs['frames'],strict=True):
            assert time <= obs['now']+1e-9
            stamp = 1000*time if sample else None
        if i<start or t['stopped']:
            continue
        j = i-start
        assert abs(obs['now']-begin-j/30)<1e-8
        last = j
        u = t['issued'][1:4]
        if u!=old:
            changes.append(j)
            steps.append(max(abs(x-y) for x,y in zip(u,old)))
            offsets.append(max(abs(x-y) for x,y in zip(u,origin)))
            if 'renewed' in t:
                renew.append(j)
            if not table(1000*obs['now'], stamp):
                missing.append(j)
        plateau = max(plateau,j-(changes[-1] if changes else -1))
        old = u
    detail = dict(seed=r['seed'], last=last, plateau=plateau, changes=len(changes), renew=renew,
                  missing=missing, step=max(steps,default=0), offset=max(offsets,default=0))
    hits = []
    for k,time in powered(r['contacts']):
        ms = round((time-begin)*1000,6)
        prior = [j for j in renew if j*1000/30 < ms-1e-6]
        hits.append(dict(seed=r['seed'], k=k, ms=ms, first=prior[0] if prior else None,
                         before=len(prior), after=len(renew)-len(prior),
                         unsupported=[j for j in missing if j*1000/30 < ms-1e-6],
                         last_change=max((j for j in changes if j*1000/30 < ms-1e-6), default=None)))
    return detail,hits


def cross(hit,rows):
    ms,j = hit['ms'], hit['first']
    covered = rows[-1]['at']>=ms
    done = j is not None and j<len(rows)
    r = rows[j] if done else None
    return dict(covered=covered, table_through=covered and all(x['ok'] for x in rows if x['at']<ms),
                ordinal=done, supported=done and r['ok'], acknowledged=done and r['ack']<ms,
                lead=done and ms-r['at']>=67, timely_table=done and r['ok'] and r['ack']<ms
                and ms-r['at']>=67, last_change_covered=hit['last_change'] is not None
                and hit['last_change']<len(rows) and rows[hit['last_change']]['at']<ms)


def totals(entries):
    return {k:sum(x[k] for x in entries) for k in entries[0]}


def compare(hits,windows):
    by_id = {i:totals([cross(h,w) for h in hits]) for i,w in windows.items()}
    leads = [h['ms']-h['first']*1000/30 for h in hits if h['first'] is not None]
    return dict(n=len(hits), ms=span([h['ms'] for h in hits]), renewed=len(leads),
                nominal_lead_ms=span(leads), nominal_67=sum(x>=67 for x in leads),
                sim_missing=sum(bool(h['unsupported']) for h in hits),
                crossings=len(hits)*len(windows), total=totals(list(by_id.values())), by_id=by_id)


def panel(name,windows,pins):
    motion,hits,waits = [],[],[]
    for i in range(4):
        path = SOURCE/name/'vision/local'/f'part-{i}.json.gz'
        data = path.read_bytes()
        pins[str(path)] = sha256(data).hexdigest()
        rows = json.loads(gzip.decompress(data))
        assert [r['offer'] for r in rows]==list(range(9))
        for r in rows:
            detail,events = movement(r)
            if r['offer']==8:
                waits.append(detail is not None)
            elif detail:
                motion.append(detail)
                hits.extend(events)
    def total(k):
        return sum(len(r[k]) for r in motion)
    return dict(active=len(motion), holds_active=sum(waits), motion=motion, hits=hits,
                changes=sum(r['changes'] for r in motion), renewed=total('renew'), missing=total('missing'),
                missing_renewed=sum(len(set(r['renew']) & set(r['missing'])) for r in motion),
                max_step=max(r['step'] for r in motion), max_offset=max(r['offset'] for r in motion),
                max_plateau=span([r['plateau'] for r in motion]),
                contacts={k:compare([h for h in hits if h['k']==k],windows)
                          for k in sorted({h['k'] for h in hits})})


def audit():
    pins = {str(p):sha256(p.read_bytes()).hexdigest() for p in
            (Path('scripts/continual/desk_window.py'),BASE/'PROTOCOL.md',SOURCE/'PROTOCOL.md',
             Path('scripts/continual/renew_motion.cjs'))}
    windows,desk = hardware(pins)
    return dict(desk=desk, panels={n:panel(n,windows,pins) for n in ('cl1434','cl1420')}, pins=pins)


if __name__=='__main__':
    start = process_time()
    result = audit()
    print(json.dumps(result['desk']))
    for name,p in result['panels'].items():
        print(name, {k:v for k,v in p.items() if k not in ('hits','motion','contacts')})
        for k,c in p['contacts'].items():
            print(k,{a:v for a,v in c.items() if a!='by_id'})
    saved = BASE/'results.json'
    if saved.exists():
        assert json.loads(saved.read_text())==json.loads(json.dumps(result))
    else:
        with saved.open('x') as out:
            print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False),file=out)
    print('CPU',round(process_time()-start,3))
