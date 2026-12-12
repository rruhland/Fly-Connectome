"""Can we recognize when waiting will put earlier successful postures out of reach?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt924_protected_cues as K,tt928_high_handoff as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt929_slew_warning')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(K.PLAN)['pins']
    pins.update(_read(H.PLAN)['pins'])
    files = [Path(__file__),H.PLAN,K.PLAN,K.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,
        method='Independent Astra proposal on seven high TT914 and TT922 '
        'rescues plus 377 TT924 protected returns. At the first visible '
        'incoming y<=0 in the fourteen earlier readings or at onset, '
        'gate by estimated vertical energy reaching 1.25 m including '
        '0.88 restitution on descent. At onset through +7 take the '
        'five nearest previously successful high cases in TT822 optical '
        'coordinates at this phase, omitting the entire test launch. '
        'Estimate the 20th to 80th percentile of the +10 references. '
        'Project the proposed next reference into that interval expanded '
        'by the remaining actuator slew budget. Evaluate the first would-be '
        'change on the factual tape. Negative control rotates targets and '
        'second control uses a local mean without slew. Oracle deadlines '
        'and paired teacher refs used only in evaluation. No physics. '
        'Exploratory, deadlines known and study rosters observed.',
        gate='For native study require first correction before loss of '
        'teacher reference reach, toward target, on >=3 of 4 mixed and '
        '>=2 of 3 TT914. At most one exposed TT910 high success, no '
        'other paid changes. Require more timely correct moves than '
        'rotation. Stop on failure.'))


def aperture(w):
    for v in w['pre']+w['ticks'][:1]:
        x = v['x']
        if x is None or x[1]>0 or x[4]>=-.85:
            continue
        z = x[2]+x[5]**2/19.62
        return .78+.88**2*(z-.78) if x[5]<0 else z
    return 0.


def stream():
    labels = {}
    for r in _read(H.PLAN)['cases']:
        c = r['case']
        labels[(c['origin'],c.get('point',0),c['leg'])] = _read(Path(r['f']))['history']
    for n,group in enumerate(_read(K.PLAN)['groups']):
        for f in group:
            g = _read(Path(f))
            for j,pt in enumerate(g.get('points',[g.get('point')])):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    h = labels.pop((f,j,k),None)
                    if not c['legal'] and h is None:
                        continue
                    assert bool(h)!=c['legal']
                    height = aperture(w)
                    if height<1.25 and not h:
                        continue
                    source = w['ticks'] if h is None else h[14:]
                    def keys(seq):
                        return [K.W.key(v['x']).tolist() if v['x'] is not None else None for v in seq[:8]]
                    yield dict(n=n,id=pt['card']['id'],j=j,k=k,paid=c['legal'],height=height,
                        high=n==4 and bool((c['eligibility'] or {}).get('slow')) and H.B.L.high(w['ticks'][10]['x']),
                        key=keys(w['ticks']),teach=keys(source),goal=source[10]['ref'][:5],
                        ref=[v['ref'][:5] for v in w['ticks'][:11]])
    assert not labels


def probe(r,rows,slew,role):
    pool = [v for v in rows if v['id']!=r['id'] and v['height']>=1.25]
    if r['height']<1.25:
        return
    for j,k in enumerate(r['key']):
        if k is None:
            continue
        valid = [v for v in pool if v['teach'][j] is not None]
        x = np.array([v['teach'][j] for v in valid])
        y = np.array([v['goal'] for v in valid])
        assert len(y)>=5
        if role=='rotate':
            y = np.roll(y,1,axis=0)
        near = y[np.argsort(np.linalg.norm(x-k,axis=1))[:5]]
        lo,hi = np.quantile(near,[.2,.8],axis=0)
        margin = (9-j)*slew
        if role=='mean':
            lo = hi = near.mean(axis=0)
            margin = 0.
        proposed = np.array(r['ref'][j+1])
        base = np.array(r['ref'][j])
        new = np.clip(np.clip(proposed,lo-margin,hi+margin),base-slew,base+slew)
        if np.max(abs(new-proposed))>1.e-9:
            toward = np.linalg.norm(new-r['goal'])<np.linalg.norm(proposed-r['goal'])
            return dict(j=j,toward=bool(toward),delta=(new-proposed).tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    slew = np.asarray(K.V.motor('base').limits[0][:5])*.8
    start = process_time()
    rows = list(stream())
    assert sum(not r['paid'] for r in rows)==7
    for r in rows:
        last = next((i for i,q in enumerate(r['ref']) if np.any(abs(np.array(q)-r['goal'])>(10-i)*slew+1.e-9)),11)-1
        r['deadline'] = last
        for role in ('local','rotate','mean'):
            r[role] = probe(r,rows,slew,role)
    stats = {}
    for role in ('local','rotate','mean'):
        alarms = [r for r in rows if r[role]]
        good = [r for r in alarms if not r['paid'] and r[role]['toward'] and r[role]['j']<=r['deadline']]
        stats[role] = dict(mixed=sum(r['n']==5 for r in good),prior=sum(r['n']==4 for r in good),
            total=len(good),protected=sum(r['paid'] for r in alarms),
            other=sum(r['paid'] and not r['high'] for r in alarms))
    a = stats['local']
    ok = a['mixed']>=3 and a['prior']>=2 and a['protected']<=1 and not a['other'] and a['total']>stats['rotate']['total']
    print(stats,ok,[r['deadline'] for r in rows if not r['paid']])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,rows=rows,slew=slew.tolist(),advance=ok,
        cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
