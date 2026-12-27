"""CL1659. Score archived first replies and audit the new decoder without simulation."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import curve_retention as run, intercept_memory as motor, return_curve_score as pilot
from .curve_retention import ROOT, context, curve, scoring

TRIALS = ROOT/'trials.json.gz'
DONORS = tuple(Path(f'artifacts/cl908_intercept_memory/train-{i}.npz') for i in range(4))


def bank():
    chunks = []
    for p in DONORS:
        assert scoring.digest(p)==json.loads(p.with_suffix('.json').read_text())['pins'][str(p)]
        with np.load(p) as data:
            chunks.append((data['keys'],data['coordinates']))
    return tuple(np.vstack(group) for group in zip(*chunks, strict=True))


def prior(game):
    point, = game['points']
    events = point['events']
    paid = [e for e in events if e['kind']=='legal_return' and e['side']==1]
    assert len(paid)==game['returns']+1
    if len(paid)>2:
        cut = paid[2]['step']
        events = [e for e in events if e['step']<=cut]
    payload = json.dumps(events, sort_keys=True, separators=(',', ':'), allow_nan=False)
    demands = [{k:r.get(k) for k in ('leg','selected_index','family','selected_sector')}
               for r in point['placements']['requested']]
    return dict(events=events, verified=sha256(payload.encode()).hexdigest(), opponent=demands,
                requests=game['requests'], obs=point['obs'], actions=point['actions'])


def audit(old, row, donors, limits):
    first = old['requests'][0]
    start = first['tick']
    assert row['obs'][:start+1] == old['obs'][:start+1]
    assert row['actions'][:start] == old['actions'][:start]
    assert row['requests'][0]['tick']==start
    assert row['requests'][0]['choice']==first['choice']
    assert len(row['actions']) == len(row['obs'])
    assert np.max(abs(np.array(row['actions']))) <= .8
    assert first['revision']['length']>4
    keys, codes = donors
    forecast = np.array(first['choice']['f'])
    idx, w = motor.address(keys, forecast)
    code = w @ codes[idx]
    ref = np.array(old['obs'][start][3])
    clock = 60*forecast[2]
    t = round(max(7., clock+code[10]))
    assert row['handoff']==t
    commands = motor.decode(code, clock, ref, limits)
    pair, why = curve.movements(commands, t, ref, limits)
    assert why==row['fallback']
    if why:
        assert row['actions']==old['actions'][:len(row['actions'])]
    else:
        actual = np.array(row['actions'][start:pilot.arrival(row)])[:, :5]
        plan = pair['coupled']
        np.testing.assert_allclose(actual[:len(plan)], plan[:len(actual)], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(pair['excursion'],row['excursion'],rtol=0,atol=1.e-12)
        assert not actual[len(plan):].any()


def compare(game, row, donors, limits):
    old = prior(game)
    assert row['uid']==game['points'][0]['card']['id']
    audit(old, row, donors, limits)
    start = old['requests'][0]['tick']
    end = min(pilot.arrival(old), pilot.arrival(row))
    scores = {}
    for mode, item in [('original',old), ('coupled',dict(row,verified=row['digest']))]:
        s = pilot.verdict(item)
        s['motion'] = pilot.movement(item, start, end)
        s['inward'] = (item['requests'][1]['revision']['length']
                       if len(item['requests'])>1 else None)
        scores[mode] = s
    base, new = scores.values()
    assert base['legal']==(game['returns']>=2)
    assert new['legal']==row['legal']
    new['vs_original'] = pilot.contrast(base,new)
    assert row['changed']==(new['legal']!=base['legal'])
    return dict(panel=row['panel'],i=row['i'],uid=row['uid'],changed=row['changed'],
                replayed=row['replayed'],fallback=row['fallback'],projection=row['excursion'],
                cue=start,end=end,scores=scores)


def totals(rows):
    scores = {k:pilot.summarize(rows,k) for k in ('original','coupled')}
    for s in scores.values():
        del s['both']  # These openings have no paired second draw.
    current = [r['scores']['coupled']['vs_original'] for r in rows]
    changes = {k:[r['uid'] for r,item in zip(rows,current,strict=True) if item[k]]
               for k in ('gained','lost')}
    return dict(n=len(rows), **scores, **changes,
                fallback=sum(bool(r['fallback']) for r in rows),
                replayed=sum(r['replayed'] for r in rows),
                verified_changes=sum(r['replayed'] and r['changed'] for r in rows),
                projected=sum(max(r['projection'] or [0])>1.e-10 for r in rows))


def original_draws(rows):
    """Exploratory selection check. Count every original draw once, no siblings."""
    pilot_rows = json.loads((curve.ROOT/'results.json').read_text())['rows']
    all_rows = rows + [r for r in pilot_rows if r['shift']==0]
    assert len({r['uid'] for r in all_rows})==len(all_rows)==48
    summary = {}
    for panel in context.PANELS:
        panel_rows = [r for r in all_rows if r['panel']==panel]
        assert len(panel_rows)==24
        old = [r['scores']['original']['legal'] for r in panel_rows]
        new = [r['scores']['coupled']['legal'] for r in panel_rows]
        gained = [r['uid'] for r,b,c in zip(panel_rows,old,new,strict=True) if c and not b]
        lost = [r['uid'] for r,b,c in zip(panel_rows,old,new,strict=True) if b and not c]
        # Marginal-count benchmark. Conditional on each total, uniform reassignment
        # would repair this many earlier losses in expectation.
        expected = (len(old)-sum(old))*sum(new)/len(old)
        summary[str(panel)] = dict(original=sum(old),coupled=sum(new),gained=gained,lost=lost,
                                   shared=sum(old)-len(lost),expected_overlap_with_losses=expected)
    return summary


def report():
    assert scoring.digest(ROOT/'PROTOCOL.md')==run.LOCK
    assert scoring.digest(curve.__file__)==run.FROZEN
    study = pilot.read(TRIALS)
    assert all(scoring.digest(k)==v for k,v in study['pins'].items())
    items = study['rows']
    assert [(r['panel'],r['i']) for r in items]==run.assignments()[:len(items)]
    panels = {n:pilot.read(p)['games'] for n,p in context.PANELS.items()}
    donors = bank()
    limits = np.array(pilot.read(pilot.LIMITS)['limits'])
    rows = [compare(panels[r['panel']][r['i']], r, donors, limits) for r in items]
    total = totals(rows)
    by_panel = {str(p):totals([r for r in rows if r['panel']==p]) for p in panels}
    base, new = (total[k] for k in ('original','coupled'))
    advance = (len(rows)==42 and new['first']==42 and base['legal']==40 and not total['lost']
               and new['motion']['encoder_rapid']<=base['motion']['encoder_rapid']
               and new['motion']['jerk_per_speed']<base['motion']['jerk_per_speed'])
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in (
        TRIALS, pilot.LIMITS, *DONORS, Path(__file__),Path(pilot.__file__),Path(motor.__file__))}
    return dict(pins=pins,active_cpu=study['cpu'],rows=rows,total=total,panels=by_panel,advance=advance,
                exploratory_original_draws=original_draws(rows) if len(rows)==42 else None)


if __name__=='__main__':
    result = report()
    with (ROOT/'results.json').open('x') as f:
        json.dump(result, f, separators=(',', ':'), allow_nan=False)
        f.write('\n')
    print(result['total']['n'], result['total']['gained'], result['total']['lost'], result['advance'])
