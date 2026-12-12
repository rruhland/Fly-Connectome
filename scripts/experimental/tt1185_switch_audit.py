"""Measure rapid consecutive placement changes on actual received shots."""
from collections import Counter
from math import atan2,degrees
from pathlib import Path
import sys
import numpy as np
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1185_switch_audit')
PLAN = ROOT/'protocol.json'
COHORTS = {905:'carry',957:'early',969:'prior',994:'prior'}
SCALES = dict(x=.24,z=.12,pace=.90,angle=15.,depth=.25)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    decks = {}
    for k,role in COHORTS.items():
        paths = sorted(ROOT.parent.glob(f'tt{k}_*/{role}-??.json.gz'))
        assert len(paths)==(48 if k==905 else 24)
        decks[str(k)] = {str(f):_hash(f) for f in paths}
    _write(PLAN,dict(cohorts=decks,script=_hash(Path(__file__)),scales=SCALES,
        method='Actual consecutive legal partner deliveries within a point. '
        'Compare at receive line y=-1.10 m and actual bounce depth. '
        'Primary flag two or more large differences, report all continuous '
        'deltas and zero, one and multiple changes. Keep angle and x '
        'related, do not claim independence. Unknown transitions separate. '
        'No transition across a restart. Compare adjacent changed pairs, '
        'median time between far contacts, flight time after legal bounce, '
        'and return rates. No hiding failures without blade contact. '
        'Historical matched analysis within each panel uses closest other '
        'start with similar current flight but zero or one change versus '
        'multiple. Require normalized Euclidean distance <=.55, no '
        'same-start, reuse controls with replacement. Descriptive only.'))


def offers(point):
    placements = point['placements']
    requests = {s['leg']:s for s in placements['requested']}
    prev = None
    for i,d in enumerate(placements['delivered']):
        assert d['near_bounce'] and d['far_contact']
        b,c = d['near_bounce'],d.get('near_contact')
        line = d.get('receive_line')
        req = requests.get(d['leg'],{})
        v = None
        if line:
            x,y,z = line['xyz']
            assert abs(y+1.1)<1e-6
            vx,vy,vz = line['velocity']
            v = dict(x=x,z=z,pace=-vy,angle=degrees(atan2(vx,-vy)),
                     depth=-b['ball'][1],vz=vz)
        r = dict(i=i,paid=bool(d['near_landed']),v=v,t=d['far_contact']['time'],
                 touched=bool(c),fallback=req.get('selected_index'),
                 after_bounce=None if not c else c['time']-b['time'],
                 contact=None if not c else c['ball'],delta=None,n=None,
                 dt=None if prev is None else d['far_contact']['time']-prev['t'])
        if prev and prev['v'] and v:
            delta = {k:abs(v[k]-prev['v'][k]) for k in SCALES}
            r.update(delta=delta,n=sum(delta[k]>=s for k,s in SCALES.items()),
                     cross=v['x']*prev['v']['x']<0 and min(abs(v['x']),abs(prev['v']['x']))>=.12)
        prev = r
        yield r


def records(games):
    rows = []
    for i,g in enumerate(games):
        before = len(rows)
        assert g['complete']
        for j,pt in enumerate(g['points']):
            rec = list(offers(pt))
            if 'credit' in pt:
                assert [a['paid'] for a in rec]==[c['legal'] for c in pt['credit']]
            rows.extend(dict(a,start=i,point=j) for a in rec)
        assert sum(a['paid'] for a in rows[before:])==g['returns']
        assert len(rows)-before==g['returns']+1
    return rows


def grade(rows):
    return [sum(r['paid'] for r in rows),len(rows)]


def quant(xs):
    vals = [x for x in xs if x is not None]
    return np.round(np.percentile(vals,[10,50,90]),4).tolist() if vals else []


def matched(rows):
    controls = [r for r in rows if r['n'] in (0,1)]
    scale = dict(SCALES,vz=.9)
    def vec(row):
        return np.array([row['v'][k]/s for k,s in scale.items()])
    pairs = []
    for r in rows:
        if r['n'] is None or r['n']<2:
            continue
        distances = [(float(np.linalg.norm(vec(r)-vec(c))),i) for i,c in enumerate(controls)
                     if c['start']!=r['start']]
        if not distances:
            continue
        d,i = min(distances)
        if d<=.55:
            pairs.append((r['paid'],controls[i]['paid'],i))
    return dict(pairs=len(pairs),multiple=sum(a for a,b,i in pairs),
                other=sum(b for a,b,i in pairs),unique=len({i for a,b,i in pairs}))


def summarize(rows):
    later = [r for r in rows if r['i']]
    valid = [r for r in later if r['n'] is not None]
    multi = [r for r in valid if r['n']>=2]
    consecutive = [b for a,b in zip(rows,rows[1:]) if b['i']>=2 and
                   a['n'] is not None and a['n']>=2 and b['n'] is not None and b['n']>=2]
    return dict(all=grade(rows),opening=grade([r for r in rows if not r['i']]),
        ongoing=grade(later),unknown=grade([r for r in later if r['n'] is None]),
        unchanged=grade([r for r in valid if not r['n']]),
        single=grade([r for r in valid if r['n']==1]),multiple=grade(multi),
        repeated=grade(consecutive),cross=grade([r for r in valid if r['cross']]),
        changes={k:grade([r for r in valid if r['delta'][k]>=s]) for k,s in SCALES.items()},
        deltas={k:quant(r['delta'][k] for r in valid) for k in SCALES},
        values={k:quant(r['v'][k] for r in later if r['v']) for k in SCALES},
        interval=quant(r['dt'] for r in later),
        bounce_to_touch=quant(r['after_bounce'] for r in later),
        no_touch=sum(not r['touched'] for r in later),
        selection=dict(Counter(str(r['fallback']) for r in later)),
        matched=matched(rows))


def run():
    p = _read(PLAN)
    assert p['script']==_hash(Path(__file__)) and p['scales']==SCALES
    out = {}
    for label,files in p['cohorts'].items():
        assert all(_hash(Path(f))==h for f,h in files.items())
        rows = records(_read(Path(f)) for f in files)
        f = ROOT/f'{label}.json.gz'
        _write(f,rows)
        s = summarize(rows)
        print(label,[s[k] for k in ('opening','unchanged','single','multiple','repeated','cross','unknown','matched','selection')],flush=True)
        out[label]=dict(rows=_hash(f),**s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),cohorts=out))


if __name__=='__main__':
    globals()[sys.argv[1]]()
