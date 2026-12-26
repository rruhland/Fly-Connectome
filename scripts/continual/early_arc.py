"""CL1441. Short, independent side-camera arcs on saved public reads."""
import gzip
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median
from time import process_time

from .blade_learning import TANGENT
from .return_revision import digest, kicks

ROOT = Path('artifacts/cl1441_early_arc')
PANELS = ('cl1434_lively_surface','cl1420_as_placed')
G = 9.81
MODES = ('reference','encoder','static')


def fit(points):
    """Position, velocity and camera stamp at the latest mark."""
    stamp = points[-1][0]
    time = [s-stamp for s,y,z in points]
    center = mean(time)
    spread = sum((t-center)**2 for t in time)
    def regress(v):
        b = sum((t-center)*x for t,x in zip(time,v,strict=True))/spread
        return mean(v)-b*center,b
    y,vy = regress([v for s,v,z in points])
    z,vz = regress([z+.5*G*(s-stamp)**2 for s,v,z in points])
    return dict(stamp=stamp,y=y,z=z,vy=vy,vz=vz)


def project(arc,now,pose,origin):
    dy,dz = TANGENT @ [q-r for q,r in zip(pose,origin,strict=True)] * .001
    disc = arc['vz']**2 + 2*G*(arc['z']-.026-dz)
    if disc <= 0:
        return
    speed = sqrt(disc)
    dt = (arc['vz']+speed)/G
    if dt <= 0:
        return
    when = arc['stamp']-.040+dt
    return dict(speed=speed, when=when, expected=30*(when-now),
                offset=float(arc['y']+dt*arc['vy']-dy), still=float(arc['y']-dy))


def reads(trace):
    previous = None
    for row in trace:
        obs = row['obs']
        active = row['started'] and not row['stopped']
        yield obs['now'],active,row['encoder'],previous,obs['samples']
        previous = row['issued'][1:4]


def predict(stream):
    """Keep the first two and first three rising marks without using flight labels."""
    origin = None
    descending = False
    last = float('-inf')
    turns = []
    points = []
    for now,active,encoder,reference,samples in stream:
        if origin is None:
            origin = encoder
        for p in samples:
            if not p:
                continue
            stamp = p['t']-.5
            if stamp <= last or stamp > now+1e-8:
                raise ValueError('Side mark out of order')
            gap = stamp-last
            last = stamp
            if p['vz'] < -.28:
                descending = True
            if not active:
                continue
            if descending and p['vz'] > .28:
                descending = False
                points = []
                turns.append(dict(turn=now, first=stamp))
            elif not turns or gap > .085+1e-9 or points is None:
                points = None
                continue
            points.append((stamp,p['y'],p['z']))
            if len(points) in (2,3):
                arc = fit(points)
                models = {k:project(arc,now,q,origin)
                          for k,q in zip(MODES,(reference,encoder,origin),strict=True)}
                turns[-1][str(len(points))] = dict(read=now, **arc, **models)
                if len(turns)==3 and len(points)==3:
                    return turns
    return turns


def ordinary(trace):
    for row in trace:
        e = row['effect']
        if row['choice'] and e['n']==3 and e['label']:
            return dict(read=row['obs']['now'],when=e['request']['time']-.5,
                        speed=-e['request']['incoming'])


def powered(hit):
    return hit['rise'] >= .045 and hit['speed'] > .05


def incoming(before,after):
    return (kicks(after['time'])-kicks(before['time']))*G/600 - before['outgoing'][2]


def grade(raw,turns):
    """Truth and archived outcomes enter the grading step only."""
    hits = raw['contacts']
    n = len(hits)
    pair = n >= 3 and all(map(powered,hits[1:3]))
    row = dict(seed=raw['seed'], offer=raw['offer'], contacts=n, pair=pair,
               turns=len(turns), label=ordinary(raw['trace']))
    for i,field in ((1,'previous'),(2,'arc')):
        row[field] = turns[i] if i < len(turns) else {}
    if pair:
        h = hits[2]
        when = hits[3]['time'] if n>3 else h['time']+2*h['outgoing'][2]/G
        row.update(third=h['time'], target=when, third_speed=incoming(hits[1],h),
                   vy=h['outgoing'][1], rise=h['rise'], touch=n>3,
                   triple=n>3 and powered(hits[3]), end=raw['end'])
        if n > 3:
            row['speed'] = incoming(h,hits[3])
        else:
            assert raw['end']=='edge'
    return row


def evidence(row,size,mode):
    if size=='label':
        p = row['label']
        if p:
            return dict(p,expected=30*(p['when']-p['read']))
    else:
        a = row['arc'].get(size)
        if a and a[mode]:
            return dict(a[mode],read=a['read'],vy=a['vy'])


def mean_or_none(v):
    return mean(v) if v else None


def report(rows,size='2',mode='reference'):
    observed = [(r,p) for r in rows if (p:=evidence(r,size,mode))]
    linked = [(r,p,30*(r['target']-p['read'])) for r,p in observed if r['pair']]
    valid = [(r,p,l) for r,p,l in linked if r['third'] < p['read'] < r['target']]
    out = dict(predictions=len(observed), no_pair=len(observed)-len(linked),
               wrong_phase=len(linked)-len(valid),
               missing=sum(r['pair'] for r in rows)-len(linked))
    if size!='label':
        alerts = [r for r,p in observed if p['expected'] >= 2-1e-8 and abs(p['offset']) > .076]
        out['public_alerts'] = dict(all=[r['seed'] for r in alerts],
                                    without_pair=sum(not r['pair'] for r in alerts),
                                    on_touch=sum(bool(r.get('touch')) for r in alerts))
    for touch in (True,False):
        sub = [(r,p,l) for r,p,l in valid if r['touch']==touch]
        timely = [(r,p) for r,p,l in sub if min(l,p['expected']) >= 2-1e-8]
        d = dict(reads=len(sub), median_lead=median(l for r,p,l in sub) if sub else None,
                 actual=[sum(l>=i-1e-8 for r,p,l in sub) for i in (2,3)],
                 predicted=[sum(p['expected']>=i-1e-8 for r,p,l in sub) for i in (2,3)],
                 both=[sum(min(l,p['expected'])>=i-1e-8 for r,p,l in sub) for i in (2,3)],
                 timely=[r['seed'] for r,p in timely])
        if size!='label':
            d.update(flags=sum(abs(p['offset'])>.076 for r,p in timely),
                     still=sum(abs(p['still'])>.076 for r,p in timely),
                     lateral_mae=mean_or_none([abs(p['vy']-r['vy']) for r,p in timely]),
                     actual_speed=mean_or_none([abs(r['vy']) for r,p in timely]),
                     flags_by_room=[sum(abs(p['offset'])>.076 and r['room']==i
                                        for r,p in timely) for i in range(4)])
        if touch:
            d.update(timing_ms=mean_or_none([1000*abs(p['when']-r['target']) for r,p in timely]),
                     speed_mae=mean_or_none([abs(p['speed']-r['speed']) for r,p in timely]))
            if size!='label':
                prior = [(r,p,r['previous'][size][mode]['speed']) for r,p in timely
                         if r['previous'].get(size,{}).get(mode)]
                d.update(common=len(prior), prior_mae=mean_or_none([abs(v-r['speed']) for r,p,v in prior]),
                         new_mae=mean_or_none([abs(p['speed']-r['speed']) for r,p,v in prior]))
                for name,sign in (('faster',1),('slower',-1)):
                    v = [(p['speed']-x)*sign>0 for r,p,x in prior
                         if (r['speed']-r['third_speed'])*sign>0]
                    d[name] = [sum(v),len(v)]
        out['touch' if touch else 'edge_proxy'] = d
    return out


def panel(folder,mode,pins):
    path = ROOT.parent/folder
    src = path/'results.json'
    pins[str(src)] = digest(src)
    baseline = json.loads(src.read_text())
    expected = baseline['pins']
    rows = []
    for g in range(4):
        f = path/mode/'local'/f'part-{g}.json.gz'
        pins[str(f)] = digest(f)
        assert expected[str(f)]==pins[str(f)]
        raw = json.loads(gzip.decompress(f.read_bytes()))
        assert [x['offer'] for x in raw]==list(range(9))
        for r in raw:
            predictions = predict(reads(r['trace']))
            row = grade(r,predictions)
            rows.append(dict(room=g,**row))
            if row['offer'] < 8:
                source = baseline['fixed'] if folder == 'cl1419_untouched' else baseline['stats'][mode]
                assert row['pair'] == (source['runs'][str(r['seed'])]>=2)
    drops = [r for r in rows if r['offer']<8]
    pairs = [r for r in drops if r['pair']]
    stats = dict(pairs=len(pairs), touches=sum(r['touch'] for r in pairs),
                 holds=sum('2' in r['arc'] for r in rows if r['offer']==8),
                 opening_pairs=sum(r['offer']==0 for r in pairs),
                 by_room=[sum(r['room']==g for r in pairs) for g in range(4)])
    models = {k:report(drops,'2',k) for k in MODES}
    models.update(three=report(drops,'3'),label=report(drops,'label'))
    t,e = models['reference']['touch'],models['reference']['edge_proxy']
    stats['returns_pass'] = bool(t['common'] and t['both'][0]*2 >= stats['touches']
                                 and t['timing_ms']<=33.3 and t['new_mae'] < t['prior_mae'])
    s = models['static']['touch']
    stats['static_returns_pass'] = bool(s['common'] and s['both'][0]*2 >= stats['touches']
                                        and s['timing_ms']<=33.3 and s['new_mae'] < s['prior_mae'])
    stats['escape_pass'] = bool(e['flags']*2 >= len(pairs)-stats['touches'] and
                                t['flags']<e['flags'] and t['flags']-e['flags']<t['still']-e['still'])
    return dict(stats=stats,models=models,rows=rows)


def run():
    start = process_time()
    files = [Path(__file__).relative_to(Path.cwd()), ROOT/'PROTOCOL.md',Path('tests/test_early_arc.py')]
    files.append(ROOT/'FOLLOWUP.md')
    files += [Path('scripts/continual')/n for n in
              ('blade_learning.py','return_revision.py','flexible_desk.py','exposure_motor.cjs')]
    pins = {str(p):digest(p) for p in files}
    groups = {folder[:6]+'_'+mode:panel(folder,mode,pins)
              for folder in PANELS for mode in ('vision','frozen')}
    assert len({tuple(r['seed'] for r in g['rows']) for g in groups.values()})==1
    validation = panel('cl1419_untouched','vision',pins)
    assert not {r['seed'] for r in validation['rows']}.intersection(
        r['seed'] for r in groups['cl1434_vision']['rows'])
    passed = groups['cl1434_vision']['stats']['escape_pass'] and all(
        groups[n[:6]+'_vision']['stats']['returns_pass'] for n in PANELS)
    return dict(groups=groups,validation=validation,passed=passed,cpu=process_time()-start,pins=pins)


if __name__=='__main__':
    data=run()
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print(data['passed'],data['cpu'])
