"""CL1683. Prefix-only optical cue and audit of already interchangeable rates."""
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import time

import numpy as np

ROOT = Path('artifacts/cl1683_early_material')
PANELS = dict(switch=('cl1652_gap_transfer','carry'), gentle=('cl1668_gentle_return','flex'),
              age=('cl1676_buffered_camera','span'), tree=('cl1678_opening_tree','tree'))
STEP = 360/4096
G = 9.81
CUT = .71
BASE = ROOT.parent/'cl1667_motor_recourse/fit.json.gz'
GRID = ROOT.parent/'cl1674_action_evidence/room.json.gz'
GROUPED = ROOT.parent/'cl1679_arrival_transfer/results.json.gz'
STAGES = ('start','exposure','positive','energy','revision')


def segment(p, q, height=.020):
    """Ballistic equivalent squared speed at a common reference height."""
    dt = q['t']-p['t']
    if dt <= 0:
        raise ValueError('Two successive marks required')
    v = (q['z']-p['z'])/dt
    z = (p['z']+q['z'])/2+G*dt**2/8
    return max(0., v*v + 2*G*(z-height))


def single(p, q, y):
    """Infer the previous low from the descending arc and fit one rising mark."""
    incoming = math.sqrt(segment(p, q))
    v = (q['z']-p['z'])/(q['t']-p['t'])
    low = (p['t']+q['t'])/2 + (v+incoming)/G
    lag = y['t']-low
    if lag<=0 or incoming<=0:
        return None
    return ((y['z']-.020)/lag+G*lag/2)/incoming


def observe(trace):
    previous, start, first, revision = None, None, None, None
    times, cues = {}, {}
    for t in trace:
        if t['stopped']:
            break
        i = t['i']
        samples = [p for p in t['obs']['samples'] if p is not None]
        assert all(p['t']<=t['obs']['now']+.5+1.e-8 for p in samples)
        if start is None:
            if not t['choice']:
                for p in samples:
                    previous = p
                continue
            start = times['start'] = i
            batch = [previous]+samples
            p,q = batch[-2:]
            assert p and q and q['vz']<0
            cues['prior'] = t['opening']['ratio']
        if revision is None and t['effect']['ratio'] is not None:
            revision = times['revision'] = i
            cues['revised'] = t['effect']['ratio']
        for y in samples:
            if first is None and y['vz']>0:
                times['positive'] = i
                first = y
                cues['single'] = single(p,q,y)
                cues['straddle'] = math.sqrt(segment(previous,y)/segment(p,q))
            elif first is not None and 'energy' not in times:
                times['energy'] = i
                for height, label in ((.010,'low'),(.020,'energy'),(.030,'high')):
                    cues[label] = math.sqrt(segment(first,y,height)/segment(p,q,height))
            previous = y
        if 'energy' in times and revision is not None:
            break
    return times, cues


def exposure(r, receipts):
    """Evaluator only. Some light could already have changed on either stream."""
    impact = r['contacts'][0]['time']
    side = wrist = None
    for d,(stamp,delta,_,end) in zip(r['detections'],receipts,strict=True):
        assert stamp == d['gate']['stamp']
        j = round(d['gate']['read']*30)
        assert abs(d['gate']['read']-j/30)<1.e-9
        if side is None and end >= impact:
            side = j
        w = d['wrist']
        if wrist is None and w and w['stamp']+(end-stamp-delta) >= impact:
            wrist = j
    return side,wrist


def bound(rate, u, v, origin, limit, age):
    delta = np.floor(rate + .32*v - .10*u + .5)
    def room(x):
        return np.minimum(x, (x+4)//2)
    cap = 4 if age>.120-1/30 else 8
    lo = np.maximum(np.maximum(-cap,v-limit),-room(34+u+np.minimum(origin,0)))
    hi = np.minimum(np.minimum(cap,v+limit),room(34-u-np.maximum(origin,0)))
    assert np.all(lo<=hi)
    return np.clip(delta, lo, hi)


def prefixes(r, early, times):
    """Check first different command only, without advancing any hypothetical state."""
    origin = np.array(r['prefix']['origin'][1:4])/STEP
    u = v = np.zeros(3)
    available = np.ones(len(early),bool)
    latest = dict()
    for t in r['trace']:
        if not t['choice']:
            continue
        i = t['i']
        for k in STAGES:
            if i == times[k]:
                latest[k] = np.flatnonzero(available).tolist()
        if i == times['revision']:
            break
        assert t['recourse']['b'] is None
        m = t['rateReadout']
        phi = np.exp(-.5*((m['h']-np.array([8.,5.,2.]))/1.6)**2)
        extra = early[available] @ phi / max(1.,sum(phi))
        d = bound(np.array(m['raw'])+extra[:,None],u,v,origin,m['limit'],t['visionBound']['age'])
        now = np.array(t['issued'][1:4])/STEP-origin
        available[available] = (d==now-u).all(1)
        assert available[t['recourse']['a']]
        v,u = now-u,now
    assert set(latest)==set(STAGES)
    return latest


def ceilings(raw, r, eligible):
    """Best lookup from the frozen CL1674 grid on the gentle history only."""
    assert raw['seed']==r['seed']
    n = np.array(raw['grid'])
    last = [t['recourse'] for t in r['trace'] if t.get('recourse')][-1]
    a, b = raw['choices'][0]
    assert (a,b)==(last['a'],last['b'])
    end = next(t['obs']['now'] for t in r['trace'] if t['stopped'])
    score = 0
    for c in r['contacts'][1:]:
        if c['time']>=end or c['speed']<=.05 or c['rise']<.045:
            break
        score += 1
    assert n[0,1,a,b]==score
    return {k:[int(n[0,1,ids].max()),int(n[:,:,ids].min((0,1)).max())]
            for k,ids in eligible.items()}


def calibrate(rows):
    """Threshold using the other installations of this panel only."""
    x = sorted(set(r['cues']['energy'] for r in rows))
    cuts = [CUT,*[(a+b)/2 for a,b in zip(x,x[1:])]]
    def rate(c, strong):
        group = [r for r in rows if r['strong']==strong]
        return sum((r['cues']['energy']>c)==strong for r in group)/len(group)
    return max(cuts, key=lambda c:(rate(c,True)+rate(c,False),-abs(c-CUT)))


def summary(rows):
    def med(x):
        return round(float(median(x)),3)
    def total(group):
        def score(k):
            v = [(r['cues'][k],r['strong']) for r in group if r['cues'][k] is not None]
            return [sum((x>CUT)==y for x,y in v),len(v)]
        return dict(n=len(group),meeting=sum(bool(r['lead']) for r in group),accuracy={k:score(k) for k in group[0]['cues']},
                    loo=sum((r['cues']['energy']>r['cut'])==r['strong'] for r in group),
                    ms={k:med([r['lead'][k] for r in group if r['lead']]) for k in STAGES},
                    activation={k:med([r['times'][k]-r['times']['start'] for r in group]) for k in STAGES})
    stats = {k:total(group) for k,group in [('all',rows),('weak',[r for r in rows if not r['strong']]),
                                           ('lively',[r for r in rows if r['strong']])]}
    for key in ('positive','energy'):
        stats[key] = [sum(r['times']['revision']-r['times'][key]>=n for r in rows) for n in (1,2,3)]
    stats['firstBefore'] = sum(r['first']>0 for r in rows)
    stats['exposedAtStart'] = sum(r['times']['exposure']<=r['times']['start'] for r in rows)
    stats['wristEarlier'] = sum(r['wrist']<r['side'] for r in rows)
    if 'options' in rows[0]:
        stats['options'] = {k:[sum(len(r['options'][k])>1 for r in rows),
                             sum(len(r['options'][k]) for r in rows)] for k in STAGES}
    if 'best' in rows[0]:
        stats['best'] = {k:np.array([r['best'][k] for r in rows]).sum(0).tolist() for k in STAGES}
    return stats


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',BASE,GRID,GROUPED]
    files.extend(Path(__file__).with_name(x) for x in ('desk_cameras.py','flexible_desk.py',
          'setup_lesson_play.py','motor_recourse.cjs','rate_feedback.cjs','stopping_play.cjs',
          'camera_brake.cjs','opening_tree.py','paired_opening_room.py'))
    grid = {r['seed']:r for r in read(GRID)['rows']}
    prior = {r['seed']: r['table'] for r in read(GROUPED)['setup']['rows']}
    early = np.array(read(BASE)['early'])
    tables, results, waits = {}, {}, {}
    for panel,(root,mode) in PANELS.items():
        rows = []
        waits[panel] = []
        for g in range(4):
            source = ROOT.parent/root/f'{mode}-{g}.json.gz'
            cost = ROOT.parent/root/f'cost-{mode}-{g}.json'
            files.extend((source,cost))
            offers = read(source)
            assert [r['offer'] for r in offers]==[0,1,2,3,4,5,8]
            for r,clock in zip(offers,json.loads(cost.read_bytes())['receipts'],strict=True):
                times,cues = observe(r['trace'])
                if not times:
                    if r['offer']!=8:
                        waits[panel].append(r['seed'])
                    continue
                assert r['offer']!=8
                side,wrist = exposure(r,clock)
                times['exposure'] = min(side,wrist)
                assert times['start'] < times['exposure'] <= times['positive']
                lead = {k:1000*(r['contacts'][1]['time']-i/30) for k,i in times.items()} if len(r['contacts'])>1 else None
                row = dict(seed=r['seed'],group=g,strong=r['level']==.78,times=times,cues=cues,
                           side=side,wrist=wrist,lead=lead,first=r['contacts'][0]['time']-times['start']/30)
                if panel in ('switch','gentle'):
                    table = prior[r['seed']]
                    row.update(tree=table['tree']['floor'],late=table['best_late']['floor'])
                if panel!='switch':
                    row['options'] = prefixes(r,early,times)
                if panel=='gentle':
                    row['best'] = ceilings(grid[r['seed']],r,row['options'])
                rows.append(row)
        for g in range(4):
            cut = calibrate([r for r in rows if r['group']!=g])
            for r in rows:
                if r['group']==g:
                    r['cut'] = cut
        tables[panel] = summary(rows)
        results[panel] = rows
        print(panel,tables[panel],flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    record = dict(tables=tables,results=results,waits=waits,cpu=time.process_time(),pins=pins)
    with (ROOT/'results.json').open('x') as f:
        json.dump(record,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
