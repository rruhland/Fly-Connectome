"""Verify mixed pressure on served trajectories and contacts, including the outer court."""
from pathlib import Path
from collections import Counter
from . import tt1286_court_games as pilot,tt1235_switch_coverage as census
from . import tt1206_arm_tempo as timing
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1287_court_audit')


def run():
    base = pilot.ROOT
    ROOT.mkdir(exist_ok=True)
    refs = [Path(m.__file__) for m in (pilot,census,timing,pilot.S)]
    refs += [Path(__file__),base/'summary.json',base/'switch.json',base/'comparison.json',
             census.ROOT/'summary.json',census.ROOT/'replies.json.gz']
    earlier = ROOT.parent/'tt1252_pressure_audit'
    refs += [earlier/'summary.json',earlier/'replies.json.gz']
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in refs}
    rows,delivery = census.collect(base,'prior',pins)
    assert not delivery['blocked']
    reply = _read(base/'summary.json')
    check = _read(base/'switch.json')
    assert reply['results']==check['source']==_hash(base/'prior.json')
    assert reply['protocol']==check['protocol']==_hash(pilot.PLAN)
    assert all(_read(base/'comparison.json')['openings'])
    assert _hash(census.ROOT/'replies.json.gz')==_read(census.ROOT/'summary.json')['receipts_sha256']
    old = _read(census.ROOT/'replies.json.gz')
    all_previous = [r for k in ('switch','earlier','fresh_prior','fresh_added') for r in old[k]]
    support = census.supported_cells()
    previous = _read(census.ROOT/'summary.json')['cohorts']['all_switch']['spatial']
    gaps = {n:set(map(tuple,previous[f'{n}d']['missing_reference_paid'])) for n in support}
    assert _hash(earlier/'replies.json.gz')==_read(earlier/'summary.json')['receipts']
    all_previous.extend(_read(earlier/'replies.json.gz'))
    info = census.summarize(rows,support,gaps)
    union = census.summarize(all_previous+rows,support,gaps)
    trajectories = []
    requests = Counter()
    for i in range(12):
        game = _read(base/f'prior-{i:02}.json.gz')
        for pt in game['points']:
            for d in pt['placements']['delivered'][1:]:
                req = pt['placements']['requested'][d['leg']]
                family = pilot.S.family(pt['card'],d['leg'])
                if family=='original':
                    family = pilot.S.low.wings.kind(req['target'])
                requests[(family,req['selected_sector'])] += 1
        trajectories.extend(timing.rows(game))
    assert len(rows)==len(trajectories)
    for r,t in zip(rows,trajectories,strict=True):
        assert (r['start'],r['point'],r['leg'],r['paid'])==(t['start'],t['point'],t['leg'],t['paid'])
        r['timing']=t
    def speed(items):
        return dict(n=len(items),legal=sum(r['paid'] for r in items),
            near=census.change.quant([r['timing']['near_pickup'] for r in items]),
            interval=census.change.quant([r['timing']['arm_interval'] for r in items]))
    speeds = dict(all=speed(rows),multiple=speed([r for r in rows if (r['n'] or 0)>=2]),
        after_bounce_150=speed([r for r in rows if (r['timing']['near_pickup'] or 1)<.15]),
        fast=speed([r for r in rows if r['v'] and r['v']['pace']>=3.9]),
        slow=speed([r for r in rows if r['v'] and r['v']['pace']<3.1]))
    receipts = ROOT/'replies.json.gz'
    _write(receipts,rows)
    report = dict(requests=[[k,v] for k,v in sorted(requests.items())],pins=pins,receipts=_hash(receipts),delivery=delivery,panel=info,
                  combined=union,pace=speeds,transitions=census.transitions(rows))
    _write(ROOT/'summary.json',report)
    print(delivery,info['overall'],speeds)
    for k,v in info['sectors'].items():
        print(k,v['offers'],v['touches_in_sector'],v['legal_touches_in_sector'])
    for k in ('2d','3d'):
        print(k,info['spatial'][k]['available'],union['spatial'][k]['available'],
              len(union['spatial'][k]['missing_reference_paid']))


if __name__=='__main__':
    run()
