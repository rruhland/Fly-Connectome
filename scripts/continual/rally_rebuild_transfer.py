"""CL1960. First-inward native comparisons, same arm, same incoming state."""
from pathlib import Path
import sys
import numpy as np

from . import rally_rebuild_pilot as pilot
from .rally_rebuild_pilot import ROOT, PILOT, direct, pins, store

PLAN = ROOT/'TRANSFER.md'
LOCK = 'a6ecfec7d2f0f52701b0b17aa41b509af0b0134667a1a70859e8635bd6fda3aa'
ROLES = ('base', 'carry', 'reset', 'frozen', 'no_revision', 'original_guard')


def inputs(panel, files):
    from . import first_states as old, split_pace_capture as capture, high_window_paths as path
    files.update(Path(m.__file__) for m in (old, capture, path, old.capture))
    initial = {}
    groups = [old.cases(k, files) for k in range(4)] if panel == 914 else [capture.cases(files)]
    for group in groups:
        for cut, point, start, j, request, _ in group:
            key = point['card']['id'], j
            assert key not in initial
            initial[key] = cut, start, request
    for s, p, m in path.cases(panel, files):
        origin, start, request = initial.pop((m['uid'], m['j']))
        assert m['first'] == start < m['t'] == request['tick']
        assert request['choice']['f'] == m['f']
        assert request['revision'] == m['revision']
        yield m, p, s, origin, start
    assert not initial


def plans(m, p, limits, bank, models, ordinary):
    tapes, logs = {}, {}
    omit = m['first']-m['credit']
    for name, model in models.items():
        if m['j'] == 1:
            model.begin()
        n = len(model.x)
        actions, detail = pilot.plans(m, p, m['credit'], limits, bank, model, ordinary)
        assert all(not u[:omit].any() for u in actions.values())
        proposals = {key: value[omit:] for key, value in actions.items()}
        check = detail['update']
        which = 'revise' if check and check[1][1] >= 1.20 else 'fixed'
        logs[name] = dict(detail, count=n, use=which)
        if name == 'carry':
            tapes.update(base=proposals['base'], no_revision=proposals['fixed'],
                         original_guard=proposals['revise'])
        else:
            np.testing.assert_array_equal(tapes['base'], proposals['base'])
        tapes[name] = proposals[which]
    return {k: tapes[k] for k in ROLES}, logs


def run(panel):
    from . import interior_contact_native as engine
    assert panel in (914, 1102)
    assert pins([PLAN])[str(PLAN)] == LOCK
    for line in PLAN.read_text().splitlines():
        if len(line) > 66 and line[64:66] == '  ':
            path = line[66:]
            assert pins([path])[path] == line[:64]
    target = ROOT/f'transfer_{panel}.json.gz'
    assert not target.exists()
    files = {Path(__file__), Path(engine.__file__), PLAN, PILOT}
    ordinary, games, bank = pilot.setup(files)
    excluded = {g['points'][0]['card']['id'] for g in games}
    models = {name: direct.Forecast(games, name) for name in ('carry', 'reset', 'frozen')}
    rows = []
    with engine.court(files) as (limits, deliver, _, checks):
        for m, p, s, origin, start in inputs(panel, files):
            assert m['uid'] not in excluded
            tapes, details = plans(m, p, limits, bank, models, ordinary)
            row = pilot.compare(m, p, s, origin, start, tapes, details, deliver)
            for role in ('carry', 'reset', 'frozen', 'original_guard'):
                detail = details['carry' if role == 'original_guard' else role]
                if not detail['update']:
                    continue
                b = row['branches'][row['index'][role]]
                if not b['reason']:
                    assert detail['update'][0] < len(b['q'])-1
                    for grade in b['grades']:
                        assert not grade['hit'] or detail['update'][0] < grade['approach'][0]*60.
            rows.append(row)
            if len(rows)%20 == 0:
                print(panel, len(rows), len(checks), round(pilot.cpu(), 2), flush=True)
        assert len(rows) == {914: 113, 1102: 115}[panel]
        assert len({r['m']['uid'] for r in rows}) == 24
        store(target, files, rows=rows, limits=limits.tolist(), checks=len(checks))
    for role in ROLES:
        wins = np.array([[g['win'] for g in b['grades']] if not b['reason'] else [False]*3
                         for r in rows for b in [r['branches'][r['index'][role]]]])
        base = np.array([r['m']['won'] for r in rows])
        print(role, wins[:, 0].sum(), wins.all(1).sum(),
              (wins[:, 0] & ~base).sum(), (~wins[:, 0] & base).sum())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run(int(sys.argv[1]))
