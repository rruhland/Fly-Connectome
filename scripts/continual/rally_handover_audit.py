"""CL1980. Audit each candidate, including duplicate commands represented by canonical branches."""
from pathlib import Path
from collections import Counter

import numpy as np

from . import rally_handover_match as match, rally_canopy_score as metrics
from .rally_handover_match import pilot, prior
from .rally_handover_pilot import read


def check(path, files, models, factory):
    data = read(path)
    files.update([Path(__file__), Path(metrics.__file__), Path(prior.metrics.__file__),
                  path, *map(Path, data['pins'])])
    archive = [dict(r, index=dict(base=0, **{k+'-role':v for k,v in r['index'].items()})) for r in data['rows']]
    prior.checked(dict(data, rows=archive))
    limits = np.asarray(data['limits'])
    cases = match.cases(data['panel'], files)
    keys = set()
    counts = Counter()
    for (m, p, start, image, begin, end), row in zip(cases, data['rows'], strict=True):
        counts['requests'] += 1
        assert row['m'] == m and start == row['start']
        identity = (m['i'], p.get('point_index', 0), m['j'])
        assert identity not in keys
        keys.add(identity)
        m['point'] = identity[1]
        row['m'] = m
        params = match.parameters(models, m, p, start, image, limits)
        library, ready, hint, ordinary, original, before = params
        assert hint == row['details']['hint']
        old = prior.branch(row, 'original')
        assert old['grades'][0]['win'] == m['won']
        assert old['grades'][0]['hit'] == bool(p['placements']['delivered'][m['j']]['near_contact'])
        np.testing.assert_allclose(old['history'], [o[2][:5] for o in p['obs'][start:m['t']+1]],
                                   atol=1.e-7, rtol=0.)
        if original is not None:
            n = min(len(old['q']), 46)
            np.testing.assert_array_equal(old['tape'][:-46], before)
            np.testing.assert_array_equal(old['tape'][-46:][:n], original[:n])
            counts['ordinary'] += 1
        for mode in row['index']:
            if mode == 'original':
                continue
            branch = prior.branch(row, mode)
            prefix, actor, label = pilot.prep(factory, mode, m, p, start, limits, params)
            detail = row['details'][mode]
            assert (label, actor.bridge, actor.trigger) == (detail['label'], detail['bridge'], detail['trigger'])
            np.testing.assert_array_equal(prefix, branch['tape'][:-46])
            if branch['reason']:
                counts['guards'] += 1
                continue
            q, ref = branch['q'], np.array(detail['cue'])
            assert min(len(q), 46) == len(branch['refs'])
            recorded = []
            issued = []
            for k, actual in enumerate(branch['refs']):
                recorded.append(ref)
                at = m['t']+k
                packet = p['obs'][at][1] if at < len(p['obs']) else None
                u = actor.command(packet, ordinary[k], np.array(q[k]), np.array(actual))
                issued.append(u)
                ref = np.clip(ref+limits[0]*u, *limits[1:])
            np.testing.assert_allclose(recorded, branch['refs'], atol=1.e-9, rtol=0.)
            np.testing.assert_array_equal(issued, branch['tape'][-46:][:len(issued)])
            counts['reissued'] += 1
            if actor.revised is not None:
                if branch['grades'][0]['hit']:
                    assert actor.revised < 60*branch['grades'][0]['approach'][0]
                counts['revised'] += 1
        counts['checks'] += sum(len(b['grades']) for b in row['branches'])
    assert counts['checks'] == data['checks']
    return data, dict(counts)


def group(rows, name, belongs):
    subset = [r for r in rows if belongs(r)]
    legal = [prior.branch(r, name)['grades'] for r in subset]
    return dict(n=len(subset), wins=sum(bool(g and g[0]['win']) for g in legal),
                stable=sum(bool(g and all(v['win'] for v in g)) for g in legal),
                hit=sum(bool(g and g[0]['hit']) for g in legal))


def metrics_for(data):
    rows = []
    for row in data['rows']:
        index = row['index']
        first = prior.branch(row, 'base')
        assert first['grades']
        m = dict(row['m'], won=first['grades'][0]['win'])
        mapping = dict(base=0, original=index['original']+1 if index['original'] != index['base'] else 0)
        for name in index:
            if name in mapping:
                continue
            branch = prior.branch(row, name)
            mapping[name] = 0 if first['tape'] == branch['tape'] else index[name]+1
        rows.append(dict(row, m=m, index=mapping, branches=[first]+row['branches']))
    report = prior.summarize(dict(rows=rows))
    for label, value in report.items():
        for key, select in [('left', lambda m: m['f'][0] <= -.15), ('right', lambda m: m['f'][0] >= .15),
                            ('center', lambda m: abs(m['f'][0]) < .15), ('later', lambda m: m['i'] >= 6),
                            ('low', lambda m: m['f'][1] < 1.1), ('late', lambda m: m['first']-m['credit'] > 22),
                            ('soon', lambda m: m['t']-m['first'] < 4), ('first', lambda m: m['i'] < 6)]:
            value[key] = group(rows, label, lambda r: select(r['m']))
        value['axes'] = metrics.axes(rows, label)
        value['routes'] = {}
        for route in sorted({r['details']['base']['label'] for r in rows}):
            selected = [r for r in rows if r['details']['base']['label'] == route]
            totals = group(selected, label, lambda r: True)
            totals['commands_changed'] = sum(r['index'][label] != 0 for r in selected)
            totals['prefix_changed'] = sum(prior.branch(r, label)['tape'][:-46] != prior.branch(r, 'base')['tape'][:-46]
                                           for r in selected)
            value['routes'][route] = totals
        changed = [r for r in rows if bool(prior.branch(r, label)['grades']
                    and prior.branch(r, label)['grades'][0]['win']) != r['m']['won']]
        for r, change in zip(changed, value['differences'], strict=True):
            change.update(point=r['m']['point'], old=r['details']['base']['label'],
                          new=r['details'][label]['label'] if label != 'original' else label)
    return report
