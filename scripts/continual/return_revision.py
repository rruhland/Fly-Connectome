"""CL1435. Optical timing revisions on unchanged public decision prefixes."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

ROOT = Path('artifacts/cl1435_return_revision')
PRIMARY = ROOT.parent/'cl1420_as_placed'
EXTERNAL = ROOT.parent/'cl1419_untouched'
G = 9.81
HZ = 30
MIN_LEAD = 2 - 1e-9


def public_reads(trace):
    """Project only the active read clock and archived outputs of the public player."""
    for entry in trace:
        choice = entry['choice']
        if not choice:
            continue
        effect = entry['effect']
        cue = effect['n'] == 2 and effect['label'] is not None
        request = effect['request'] if cue else None
        yield (entry['obs']['now'], choice['period'], choice['h'],
               None if not request else (request['time']-.5, -request['incoming']))


def forecast(reads):
    """Stop on first optical revision, including when too late to use."""
    out = {}
    for now, period, h, cue in reads:
        if not out and period is not None:
            out.update(first=now, arrival=now+h/HZ, base=G*period/(2*HZ))
        if not cue or not out or now <= out['first']:
            continue
        request, optical = cue
        shift = request-out['arrival']
        change = G*shift/2
        lead = HZ*(request-now)
        out.update(read=now, revised=request, lead=lead, original_lead=HZ*(out['arrival']-now),
                   usable=lead >= MIN_LEAD, signed=out['base']+change,
                   reverse=out['base']-change, optical=optical)
        break
    return out


def kicks(seconds):
    """The .21 and .96 control phases already include the following 600 Hz kick."""
    from math import ceil
    return ceil(600*seconds - 1e-8)


def grade(prediction, hits):
    second = len(hits) >= 2 and hits[1]['rise'] >= .045 and hits[1]['speed'] > .05
    out = dict(powered=second, touch=len(hits) >= 3)
    if not out['touch']:
        return out
    prev, contact = hits[1:3]
    at = contact['time']
    count = kicks(at)-kicks(prev['time'])
    speed = count*G/600 - prev['outgoing'][2]
    out.update(at=at, speed=speed, kicks=count)
    if 'first' in prediction:
        out['initial_lead'] = HZ*(at-prediction['first'])
    if 'read' in prediction:
        out['actual_lead'] = HZ*(at-prediction['read'])
        out['early'] = out['actual_lead'] >= MIN_LEAD
    return out


def comparison(rows, fallback=False):
    if not rows:
        return dict(n=0)
    def value(row, key):
        if fallback and not row.get('usable'):
            return row['arrival' if key in ('arrival', 'revised') else 'base']
        return row[key]
    def error(row, key):
        return abs(value(row,key)-row['speed'])
    def mae(key, group):
        return mean(error(r,key) for r in group)
    def delta(rows):
        return mae('base',rows)-mae('signed',rows) if rows else None
    leave = [delta([r for r in rows if r['room'] != g]) for g in range(4)]
    return dict(n=len(rows),
                speed={k:mae(k,rows) for k in ('base','signed','reverse','optical')},
                timing_ms={k:1000*mean(abs(value(r,k)-r['at']) for r in rows)
                           for k in ('arrival','revised')},
                helped=sum(error(r,'signed') < error(r,'base') for r in rows),
                hurt=sum(error(r,'signed') > error(r,'base') for r in rows),
                correct_sign=sum((value(r,'signed')-r['base'])*(r['speed']-r['base']) > 0
                                 for r in rows),
                omitted_gain=leave)


def summary(rows):
    thirds = [r for r in rows if r['touch']]
    linked = [r for r in thirds if 'first' in r]
    revised = [r for r in linked if 'read' in r]
    early = [r for r in revised if r['early']]
    both = [r for r in early if r['usable']]
    primary = comparison(both)
    speed = primary.get('speed')
    passed = bool(speed and 2*len(both) >= len(thirds)
                  and speed['signed'] <= .9*min(speed['base'],speed['reverse'])
                  and all(g is not None and g > 0 for g in primary['omitted_gain']))
    return dict(drops=len(rows), contacts=len(thirds), forecasts=sum('first' in r for r in rows),
                predicted_misses=sum('first' in r and not r['touch'] for r in rows),
                revisions_on_misses=sum('read' in r and not r['touch'] for r in rows),
                usable_on_misses=sum(bool(r.get('usable')) and not r['touch'] for r in rows),
                unforecast=len(thirds)-len(linked), missing=len(linked)-len(revised),
                revisions=len(revised), late=len(revised)-len(early),
                public_gate=sum(r['usable'] for r in revised),
                original_lead_two=sum(r['original_lead'] >= MIN_LEAD for r in revised),
                primary=primary, actual_early=comparison(early), all_revisions=comparison(revised),
                public_rule=comparison(linked,True), passed=passed)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(root, mode, pins):
    audit = root/'results.json'
    pins[str(audit)] = digest(audit)
    expected = json.loads(audit.read_text())['pins']
    rows = []
    for g in range(4):
        path = root/mode/'local'/f'part-{g}.json.gz'
        pins[str(path)] = digest(path)
        assert pins[str(path)] == expected[str(path)]
        records = json.loads(gzip.decompress(path.read_bytes()))
        assert [r['offer'] for r in records] == list(range(9))
        for r in records:
            predicted = forecast(public_reads(r['trace']))
            row = dict(seed=r['seed'], room=g, offer=r['offer'], **predicted)
            row.update(grade(predicted,r['contacts']))
            rows.append(row)
    assert len({r['seed'] for r in rows}) == len(rows)
    drops = [r for r in rows if r['offer'] != 8]
    holds = [r for r in rows if r['offer'] == 8]
    assert all('first' not in r and not r['touch'] for r in holds)
    return dict(all=summary(drops), powered=summary([r for r in drops if r['powered']]),
                opening=summary([r for r in drops if r['offer']==0]), rows=rows)


def run():
    start = process_time()
    sources = [Path(__file__).relative_to(Path.cwd()), ROOT/'PROTOCOL.md',
               Path('tests/test_return_revision.py')]
    sources += [Path('scripts/continual')/p for p in (
        'next_flight.cjs','motion_window.py','sliding_drop.py','flexible_desk.py','fast_impact.cpp')]
    pins = {str(p):digest(p) for p in sources}
    panels = dict(vision=load(PRIMARY,'vision',pins), frozen=load(PRIMARY,'frozen',pins),
                  validation=load(EXTERNAL,'vision',pins))
    ids = {k:{r['seed'] for r in panel['rows']} for k,panel in panels.items()}
    assert ids['vision'] == ids['frozen'] and ids['vision'].isdisjoint(ids['validation'])
    passed = all(panels[k]['all']['passed'] for k in ('vision','validation'))
    return dict(panels=panels, passed=passed, pins=pins, cpu=process_time()-start)


if __name__ == '__main__':
    result = run()
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    print(result['passed'],result['cpu'])
