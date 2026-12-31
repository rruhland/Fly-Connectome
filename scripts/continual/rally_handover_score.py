"""CL1980. Reproduce every branch command and compare to the same joint control."""
from pathlib import Path
import json
import sys

from . import rally_handover_audit as audit, rally_handover_confirm as test
from .rally_handover_confirm import ROOT, player, dev, pins
from .rally_handover_pilot import prior, read, cpu, source, Models, PILOT

REPORT = ROOT/'results.json'
INTERFACE = ROOT/'interface_settle.json'
PANELS = (*dev.DEV, *test.PANELS)


class Cached(Models):
    """Share immutable practice fits across development policies."""
    def __init__(self, files):
        super().__init__(files)
        self.cache = {}

    def model(self, leave):
        if leave not in self.cache:
            self.cache[leave] = super().model(leave)
        return self.cache[leave]


def address(r):
    m = r['m']
    return (m['uid'], m['j'], m['t'], *m['f'])


def changed_windows(rows, name):
    changed = [r for r in rows if prior.branch(r, name)['tape'] != prior.branch(r, 'base')['tape']]
    assert changed
    first = prior.motion(changed, 'base')
    after = prior.motion(changed, name)
    return dict(changed=len(changed), before=first, after=after)


def controls(rows):
    return {address(r): {k:prior.branch(r, k)['grades'] for k in ('original', 'base')} for r in rows}


def versions(panel):
    if panel == 909:
        yield 'initial', PILOT, player.prior.Move
        yield 'release', dev.release.OUT, dev.release.Release
    if panel in dev.DEV:
        yield 'focus', dev.match.path(panel), dev.focus.Focus
        yield 'range', dev.path(panel), dev.Range
    yield 'settle', player.path(panel), player.Turn


def run():
    assert not REPORT.exists()
    files = test.files() | {Path(__file__), INTERFACE}
    proof = json.loads(INTERFACE.read_bytes())
    assert pins(proof['pins']) == proof['pins']
    models = Cached(files)
    observations, counts, identities, cost = {}, {}, {}, {}
    for panel in PANELS:
        earlier = None
        for name, path, factory in versions(panel):
            data, checked = audit.check(path, files, models, factory)
            rows = data['rows']
            assert len(controls(rows)) == len(rows)
            if earlier is None:
                earlier = controls(rows)
            else:
                assert earlier == controls(rows)
            results = audit.metrics_for(data)
            panel_result = dict(checks=checked, scores=results, cpu=data['cpu'])
            print(panel, name, checked, 'cpu', round(cpu(),2), flush=True)
            if name == 'settle':
                panel_result['interventions'] = changed_windows(rows, name)
                panel_result['active_changes'] = {label:sum(
                    r['details']['base']['label'] == label and
                    prior.branch(r, 'base')['tape'] != prior.branch(r, name)['tape']
                    for r in rows) for label in ('wide', 'low')}
                for label in ('base', 'settle', 'stale', 'no_clock', 'early', 'damped'):
                    score = results[label]
                    print(label, score['legal'], score['stable'], score['gains'], score['displaced'], flush=True)
                ids = {r['m']['uid'] for r in rows}
                if panel == 1102:
                    assert all(ids.isdisjoint(l) for l in identities.values())
                identities[panel] = ids
                if panel == 1970:
                    common = set(earlier).intersection(joint)
                    panel_result['shared_joint'] = dict(ids=len(ids.intersection(identities[1979])),
                        forecasts=len(common), other={role:audit.group(rows, role, lambda r:address(r) not in common)
                                                    for role in ('original','base','settle')})
                if panel == 1979:
                    joint = set(earlier)
            observations.setdefault(panel, {})[name] = panel_result
            counts[name] = counts.get(name, 0)+checked['reissued']
            key = (name, panel) if name == 'focus' else (name, panel in test.PANELS)
            cost[key] = max(cost.get(key, 0), data['cpu'])
            del data, rows
    for panel in (909, 914):
        cost['capture', panel] = json.loads(source.proof(panel).read_bytes())['cpu']
    cost['interface', 'settle'] = proof['cpu']
    retained = sum(cost.values())+cpu()
    REPORT.write_text(json.dumps(dict(panels=observations, interface=proof['counts'], verified=counts,
                          pins=pins(files), cost={str(k):v for k, v in cost.items()},
                          retained=retained, cpu=cpu()), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    sys.setrecursionlimit(7300)
    run()
