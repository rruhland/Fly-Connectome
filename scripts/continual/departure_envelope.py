"""CL1454. Public decision-time departure evidence and fixed-history falsification."""
from collections import deque
from hashlib import sha256
import gzip
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import median
from time import process_time

from .departure_turns import turns

ROOT = Path('artifacts/cl1454_departure_envelope')
STEP = 360/4096
EPS = 1e-9
R = .076
CASES = {f'{b:+d}mm_{s}%': (b/1000, s/100, 0) for b in (0, -10, 10) for s in (100, 90, 110)}
CASES.update(thirds=(0., 1., 3), blank=(0., 1., 1))
NOMINAL = '+0mm_100%'
OLDER = ('cl1412_steady_grip/repeat', 'cl1412_steady_grip/fresh', 'cl1414_fixed_handle/vision')
PLAYERS = ('cl1442_renew_motion', 'cl1448_pitch_coast')


def lower(track):
    """All times in seconds, distances in metres. No motor state or outcome."""
    (a,x,*_), (b,y,*_), (c,z,height,v,_,up) = track
    gap = height - .026 - max(0., up) - .020
    v -= .30
    horizon = min(.080, (v+sqrt(v*v+2*9.81*gap))/9.81) if gap > 0. else 0.
    sign = 1 if z > 0 else -1
    speed = min(.700, sign*(y-x)/(b-a), sign*(z-y)/(c-b))
    if speed <= 0:
        return None
    shift = max(0., *(sign*p[4] for p in track))
    return (sign*x + speed*(c-a+horizon) - .010)/1.10 - 1.10*shift


class Envelope:
    """Reset per offer. Latch only when ready() is true inside a renewed readout."""
    def __init__(self):
        self.rest = []
        self.lock = None
        self.track = deque(maxlen=3)
        self.stamp = None

    def add(self, stamp, face, point, now):
        if stamp > now+EPS or self.stamp is not None and stamp <= self.stamp:
            raise ValueError('Noncausal camera frame')
        if self.stamp is not None and stamp-self.stamp > .070:
            self.track.clear()
        self.stamp = stamp
        if not face or len(face)<3 or face[2]<=0 or not all(map(isfinite, face[:3])):
            self.track.clear()
            return
        if self.lock is None:
            self.rest.append(face[:3])
            if len(self.rest)==5:
                self.lock = tuple(map(median, zip(*self.rest)))
        if not point or self.lock is None or not all(isfinite(point[k]) for k in ('y','z','vz')):
            self.track.clear()
            return
        u,v,r = self.lock
        self.track.append((stamp,point['y'],point['z'],point['vz'],R*(face[0]-u)/r,R*(v-face[1])/r))

    def ready(self, now):
        if len(self.track)<3 or not 0<=now-self.stamp<=.070:
            return False
        bound = lower(self.track)
        return bound is not None and bound>R


def eligibility(trace, verify):
    seen = 0
    reads = set()
    for i,t in enumerate(trace):
        if t['choice']:
            assert t['started'] and not t['stopped']
            e = t['effect']
            request = e['request']
            if e['n']>=2 and request:
                h = 30*(request['time']-.5-t['obs']['now'])
                if h<=0:
                    seen = e['n']
                if seen:
                    reads.add(i)
                    if verify:
                        p = min(12.,max(3.,-request['incoming']*60/9.81))
                        log = t['renewed']
                        assert log['seen']==seen and abs(log['p']-p)<EPS
                        assert abs(log['h']-h-(p if seen==e['n'] else 0))<EPS
        if verify:
            assert bool(t.get('renewed'))==(i in reads)
    return reads


def diagnostic(observations):
    """Post-hoc reason for abstention at a specified nominal read."""
    eye = Envelope()
    for obs in observations:
        for mark,(stamp,face) in zip(obs['samples'],obs['frames'],strict=True):
            eye.add(stamp,face,mark,obs['now'])
    if len(eye.track)<3:
        return 'incomplete'
    if obs['now']-eye.stamp>.070:
        return 'stale'
    value = lower(eye.track)
    if value is None:
        return 'direction'
    return 'margin' if value<=R else 'ready'


def decisions(observations, eligible, bias, scale, every):
    """Only public inputs reach the decisions. Timing stresses alter cue support only."""
    eye = Envelope()
    alerts, starts = {}, {}
    count = 0
    for i,obs in enumerate(observations):
        if len(starts)==2:
            break
        now = obs['now']
        for mark,(stamp,face) in zip(obs['samples'],obs['frames'],strict=True):
            count += 1
            if every and count%every==0:
                # Explicitly unavailable packet. No inference of motion in a gap.
                mark = face = None
            if mark:
                mark = dict(mark,y=mark['y']*scale+bias)
                if abs(mark['y'])>R:
                    alerts.setdefault('fixed',i)
            eye.add(stamp, face, mark, now)
        ready = eye.ready(now)
        if ready:
            alerts.setdefault('envelope',i)
        if i in eligible:
            if 'fixed' in alerts:
                starts.setdefault('fixed',i)
            if ready:
                starts.setdefault('envelope',i)
    return alerts, starts


def coast(old, prior, origin):
    def one(x, p, o):
        v = x-p
        d = max(0,v-4)+min(0,v+4)
        relative = max(-34,min(34,x-o+d))
        return max(-34,min(34,o+relative))
    return tuple(one(*a) for a in zip(old,prior,origin,strict=True))


def pitch(values):
    counts = tuple(round(v/STEP) for v in values[1:4])
    assert all(i*STEP==v for i,v in zip(counts,values[1:4],strict=True))
    return counts


def events(tape, start, stop):
    out = []
    for axis in zip(*tape[start:stop],strict=True):
        out.append({i+start:v for i,v in turns([x*STEP for x in axis]).items()})
    return out


def opportunity(r, eligible, j):
    tr = r['trace']
    origin = pitch(r['prefix']['origin'])
    old = [pitch(t['issued']) for t in tr]
    new = old.copy()
    first = None
    stop = next((i for i,t in enumerate(tr) if t['stopped']),len(tr))
    assert 2<=j<stop
    for i in range(j,stop):
        assert i in eligible, 'Non-contiguous renewal, cannot impute interim commands'
        new[i] = coast(new[i-1],new[i-2],origin)
        if new[i]!=old[i] and first is None:
            first = i
        assert all(abs(x)<=34 and abs(x-o)<=34 and abs(x-p)<=8
                   for x,o,p in zip(new[i],origin,new[i-1],strict=True))
    if first is None:
        return {}
    start = next(i for i,t in enumerate(old) if t!=origin)-1
    assert 0<=start<j
    actual = [tuple(x/STEP for x in t['measured'][1:4]) for t in tr]
    before, after, measured = (events(q,start,stop) for q in (old,new,actual))
    def rapid(series):
        return sum(flag for a in series for i,(_,flag) in a.items() if i>=first)
    count = matched = 0
    for a,m in zip(before,measured,strict=True):
        for i,(sign,fast) in m.items():
            if fast and i>first:
                count += 1
                matched += any(k in a and a[k][0]==sign for k in range(max(first,i-4),i))
    return dict(change=first,issued=rapid(before),after=rapid(after),measured=count,matched=matched)


def grade(contacts, times, i):
    hits = []
    for c in contacts[1:]:
        if c['speed']<=.05 or c['rise']<.045:
            break
        hits.append(c['time'])
    future = [c['time'] for c in contacts if c['time']>times[i]+EPS]
    return dict(i=i,ms=round(1000*times[i],3),physical=len(future),
                next_ms=round(1000*(future[0]-times[i]),3) if future else None,
                powered=sum(t>times[i]+EPS for t in hits))


def row(r, group, room, shadow):
    trace = r['trace']
    observations = [t['obs'] for t in trace]
    times = [o['now'] for o in observations]
    reads = eligibility(trace,not shadow)
    active = any(t['started'] for t in trace)
    if r['offer']==8:
        assert not active and not reads
    stop = next((i for i,t in enumerate(trace) if t['stopped']),len(trace))
    events_by_start = {}
    comparisons = {}
    for name, stress in CASES.items():
        alerts, starts = decisions(observations[:stop],reads,*stress)
        cases = {}
        for kind,i in alerts.items():
            j = starts.get(kind)
            data = dict(alert=grade(r['contacts'],times,i))
            if j is not None:
                data['eligible'] = grade(r['contacts'],times,j)
                if j not in events_by_start:
                    events_by_start[j] = opportunity(r,reads,j)
                m = events_by_start[j]
                if m:
                    data['change'] = {**grade(r['contacts'],times,m['change']),
                                      **{k:v for k,v in m.items() if k!='change'}}
            cases[kind] = data
        if cases:
            comparisons[name] = cases
    nominal = comparisons.get(NOMINAL,{})
    attempts = nominal.get('fixed',{})
    why = None
    if 'change' in attempts:
        why = diagnostic(observations[:attempts['change']['i']+1])
    if group.startswith(PLAYERS[1]):
        assert 'change' not in attempts, 'Fixed nominal coast must reproduce CL1448 receipts'
    return dict(group=group,room=room,offer=r['offer'],seed=r['seed'],active=active,at_fixed_change=why,
                stop=stop,renewals=len(reads),cases=comparisons)


def summary(rows, name, kind):
    found = [r['cases'].get(name,{}).get(kind,{}) for r in rows]
    out = {}
    for key in ('alert','eligible','change'):
        items = [x[key] for x in found if key in x]
        out[key] = dict(n=len(items),later=sum(bool(x['physical']) for x in items),
                        powered=sum(x['powered'] for x in items))
        if key=='change':
            out[key].update({k:sum(x[k] for x in items) for k in ('issued','after','measured','matched')})
    return out


def run():
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path('tests/test_departure_envelope.py')}
    files.update(Path('scripts/continual')/n for n in (
        'renew_motion.cjs','pitch_coast.cjs','execution_memory.cjs','departure_turns.py',
        'edge_forks_score.py','as_placed.py','fixed_handle.py','steady_grip.py','local_rooms.py',
        'session_play.py','flex_play.py','edge_forks.cjs'))
    forks = ROOT.parent/'cl1452_edge_forks/results.json'
    files.add(forks)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    rows, stats = {}, {}
    for player in (*PLAYERS,'older'):
        panels = OLDER if player=='older' else [f'{player}/{p}/{mode}' for p in ('cl1434','cl1420')
                                                for mode in ('vision','frozen')]
        group = rows[player] = []
        per = {}
        for panel in panels:
            data = []
            src = Path('artifacts')/panel.split('/')[0]/'results.json'
            meta = src.read_bytes()
            pins[str(src)] = sha256(meta).hexdigest()
            source_pins = json.loads(meta)['pins']
            for room in range(4):
                file = Path('artifacts')/panel/'local'/f'part-{room}.json.gz'
                raw = file.read_bytes()
                pins[str(file)] = sha256(raw).hexdigest()
                assert pins[str(file)]==source_pins[str(file)]
                source = json.loads(gzip.decompress(raw))
                assert [r['offer'] for r in source]==list(range(9))
                data.extend(row(r,panel,room,player=='older') for r in source)
            group.extend(data)
            per[panel] = {kind:summary(data,NOMINAL,kind) for kind in ('fixed','envelope')}
        def report(records):
            return {case:{kind:summary(records,case,kind) for kind in ('fixed','envelope')} for case in CASES}
        stats[player] = dict(panels=per,overall=report(group),
                             opening=report([r for r in group if not r['offer']]),
                             waiting=sum(r['offer']==8 for r in group),active=sum(r['active'] for r in group),
                             renewed=sum(r['renewals'] for r in group))
    seed_sets = [{r['seed'] for r in rr if r['offer']!=8} for rr in rows.values()]
    assert seed_sets[0]==seed_sets[1] and len(seed_sets[0])==32 and len(seed_sets[2])==96
    assert not seed_sets[0]&seed_sets[2]
    exposures = []
    for r in rows[PLAYERS[1]]:
        cues = r['cases'].get('+10mm_100%',{})
        if cues.get('fixed',{}).get('eligible',{}).get('powered'):
            exposures.append(dict(group=r['group'],seed=r['seed'],cues=cues))
    assert len(exposures)==4
    actual = {(f"{PLAYERS[1]}/{x['panel']}/{x['mode']}",x['seed']):x['first']
              for x in json.loads(forks.read_text())['comparisons']}
    assert {(x['group'],x['seed']):x['cues']['fixed']['change']['i'] for x in exposures}==actual
    nominal = stats[PLAYERS[0]]['overall'][NOMINAL]
    a,b = (nominal[k]['change'] for k in ('fixed','envelope'))
    clean = all(not case['envelope']['eligible']['later'] for d in stats.values() for case in d['overall'].values())
    gate = clean and b['after']<b['issued'] and all(2*b[k]>=a[k] for k in ('issued','measured'))
    return dict(rows=rows,stats=stats,exposures=exposures,gate=gate,pins=pins)


if __name__=='__main__':
    start = process_time()
    result = run()
    dest = ROOT/'results.json'
    text = json.dumps(result,sort_keys=True,allow_nan=False)+'\n'
    if dest.exists():
        assert dest.read_text()==text
    else:
        with dest.open('x') as f:
            f.write(text)
    print('Gate',result['gate'],'CPU seconds',round(process_time()-start,3))
