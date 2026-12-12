"""Decompose same-arm timing on earned physical returns, including misses."""
from pathlib import Path
import sys
from . import tt1185_switch_audit as audit
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1206_arm_tempo')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    cohorts = {}
    for n in (1186,1187,1189,1205):
        files = sorted(ROOT.parent.glob(f'tt{n}_*/prior-??.json.gz'))
        assert len(files)==12
        cohorts[str(n)] = {str(f):_hash(f) for f in files}
    _write(PLAN,dict(code=_hash(Path(__file__)),cohorts=cohorts,
        method='Decompose the time between consecutive arm contacts. Match '
        'the alternating contacts in TT1190, measuring B to B instead of A to A. '
        'Retain time until the receiving bounce when the arm misses. Compare '
        'the sum of two flights excluding all post-bounce time to the human '
        'median, a descriptive lower bound at these actual flight durations. '
        'Same-point replies only and TT1205 obstruction excluded.'))


def rows(game):
    for j,pt in enumerate(game['points']):
        ds = pt['placements']['delivered']
        credits = pt['counted_times']
        for k,(a,b) in enumerate(zip(ds,ds[1:])):
            if game.get('rulings') and game['rulings'][j]=='blocked' and k+2==len(ds):
                continue
            t0 = a['near_contact']['time']
            t1 = credits[k]
            t2 = b['far_contact']['time']
            t3 = b['near_bounce']['time']
            assert t0<t1<t2<t3
            r = dict(start=game['index'],point=j,leg=k+1,paid=b['near_landed'],
                     out_flight=t1-t0,far_pickup=t2-t1,in_flight=t3-t2,
                     until_bounce=t3-t0,flight_sum=t1-t0+t3-t2,
                     out_total=t2-t0,near_pickup=None,in_total=None,arm_interval=None)
            if b['near_contact']:
                t4 = b['near_contact']['time']
                assert t4>t3
                r.update(near_pickup=t4-t3,in_total=t4-t2,arm_interval=t4-t0)
            yield r


def report():
    p = _read(PLAN)
    assert p['code']==_hash(Path(__file__))
    results = {}
    for label,files in p['cohorts'].items():
        records = []
        for f,h in files.items():
            assert _hash(Path(f))==h
            records.extend(rows(_read(Path(f))))
        fields = list(records[0])[4:]
        stats = dict(n=len(records),touched=sum(r['arm_interval'] is not None for r in records),
                     over_before_pickups=sum(r['flight_sum']>1.15 for r in records),
                     over_at_near_bounce=sum(r['until_bounce']>1.15 for r in records),
                     quantiles={k:audit.quant([r[k] for r in records]) for k in fields})
        results[label]=dict(stats=stats,records=records)
        print(label,stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results))


if __name__=='__main__':
    globals()[sys.argv[1]]()
