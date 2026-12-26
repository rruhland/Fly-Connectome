"""CL1493. Award-only action memory and scoring of independent table opportunities."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import queued_motion_trials as prior

ROOT = Path('artifacts/cl1493_interactive_credit')
ACTIONS = ('original', 'alternative')
MATERIALS = ('stock', 'medium')
ROLES = ('update', 'original', 'alternative', 'reversed', 'wins', 'faults', 'reset')


@dataclass
class Credit:
    """The controller sees a single bit after taking its own action."""
    rule: str = 'update'

    def __post_init__(self):
        if self.rule not in ROLES:
            raise ValueError(self.rule)
        self.index = int(self.rule == 'alternative')
        self.confidence = 0

    def choose(self):
        return ACTIONS[self.index]

    def observe(self, award):
        if type(award) is not bool:
            raise ValueError('Expected the selected legal bit')
        if self.rule in ACTIONS:
            return
        if (self.rule == 'wins' and not award) or (self.rule == 'faults' and award):
            return
        self.confidence = min(2, self.confidence+(1 if award != (self.rule == 'reversed') else -1))
        if self.confidence < 0:
            self.index = 1-self.index
            self.confidence = 0


def opportunities(rows, material):
    paired = [dict(game=r['game'], id=r['id'], leg=r['leg'], arms=r[material]['arms']) for r in rows]
    stats = prior.report(paired, ACTIONS)
    for action, other in (ACTIONS, ACTIONS[::-1]):
        entry = stats[action]
        entry['stable'] = sum(all(r['arms'][action]['wins']) for r in paired)
        saves = [r for r in paired if all(r['arms'][action]['wins']) and not any(r['arms'][other]['wins'])]
        entry['robust'] = [[r['id'], r['leg']] for r in saves]
        entry['robust_launches'] = [len({r['id'] for r in saves if r['game']//12 == k}) for k in (0, 1)]
    matched = [[r['arms'][a]['exit'] for a in ACTIONS] for r in paired
               if all(r['arms'][a]['exit'] is not None for a in ACTIONS)]
    delta = [np.subtract(b, a) for a, b in matched]
    stats['outgoing'] = dict(n=len(delta), median=np.median(delta, axis=0).tolist() if delta else None)
    return stats


def run_order(rows, initial):
    """Hidden changes are part of the evaluator. Only the selected grade reaches Credit."""
    players = {role:Credit(role) for role in ROLES}
    turns = []
    for row in rows:
        if row['leg'] == 0:
            players['reset'] = Credit('reset')
        phase = int(row['game'] >= 6)+int(row['game'] >= 18)
        material = MATERIALS[(initial+phase) % 2]
        arms = {}
        choices = {}
        for role, player in players.items():
            action = player.choose()
            choices[role] = [action, player.confidence]
            arm = row[material]['arms'][action]
            arms[role] = arm
            player.observe(arm['legal'])
        turns.append(dict(game=row['game'], id=row['id'], leg=row['leg'], phase=phase,
                          material=material, choices=choices, arms=arms))
    return turns


def totals(turns):
    report = prior.report(turns, ROLES)
    for role, entry in report.items():
        entry['against'] = entry['against'] if role == 'update' else {}
        entry['stable'] = sum(all(t['arms'][role]['wins']) for t in turns)
        entry['alternative'] = sum(t['choices'][role][0] == 'alternative' for t in turns)
        entry['phase'] = []
        for k in range(3):
            group = [t['arms'][role]['legal'] for t in turns if t['phase'] == k]
            entry['phase'].append(dict(n=len(group), legal=sum(group), first=group[0] if group else None,
                                       first_five=sum(group[:5])))
    return report


def feedback(rows):
    orders = {}
    pooled = []
    for i, initial in enumerate(MATERIALS):
        turns = run_order(rows, i)
        pooled.extend(turns)
        trace = [{k:v for k, v in t.items() if k != 'arms'} for t in turns]
        orders[initial] = dict(stats=totals(turns), trace=trace)
    # Group both orders by the same game. A best-game deletion removes both copies.
    pooled_stats = totals(pooled)
    for s in pooled_stats.values():
        del s['phase']
    return dict(orders=orders, pooled=pooled_stats)


def gate(opportunity, full, openings):
    gates = {}
    for i, material in enumerate(MATERIALS):
        act = opportunity[material][ACTIONS[i]]
        gates[material] = (min(act['robust_launches']) >= 2 and
                           act['against'][ACTIONS[1-i]]['trimmed'] > 0)
    a, b = (full['pooled'][r] for r in ('update', 'original'))
    gates['credit'] = all(a['against'][role]['trimmed'] > 0
                          for role in ('original', 'alternative', 'reversed', 'wins', 'faults'))
    gates['orders'] = all(d['stats']['update']['legal'] >= d['stats']['original']['legal']
                           for d in full['orders'].values())
    gates['stable'] = a['stable'] >= b['stable']
    gates['opening'] = openings['pooled']['update']['legal'] >= openings['pooled']['original']['legal']
    gates['motion'] = all(a[k][m] <= 1.1*b[k][m] for k in ('issued', 'measured')
                          for m in ('turns', 'jerk_speed'))
    return gates


def summarize(rows):
    seq = [(r['game'], r['leg']) for r in rows]
    if sorted(set(seq)) != seq:
        raise ValueError('Duplicate or out-of-order exposure')
    launches = {r['id']:r['game'] for r in rows}
    if len(set(launches.values())) != len(launches) or any(launches[r['id']] != r['game'] for r in rows):
        raise ValueError('Mismatched launch and game')
    opportunity = {m:opportunities(rows, m) for m in MATERIALS}
    openings = feedback([r for r in rows if r['leg'] == 0])
    full = feedback(rows)
    gates = gate(opportunity, full, openings)
    gates['complete'] = len(rows) == 93 and len(launches) == 24 and set(seq) >= {(i, 0) for i in range(24)}
    return dict(opportunity=opportunity, full=full, openings=openings, gates=gates,
                fallbacks=sum(v is not None for r in rows for v in r['fallback']),
                decision='interactive_test' if all(gates.values()) else 'stop')


def main():
    files = [ROOT/'branches.json', ROOT/'practice.json', Path(__file__), Path(prior.__file__)]
    doc, practice = [json.loads(p.read_text()) for p in files[:2]]
    assert all(prior.digest(k) == v for d in (doc, practice) for k, v in d['pins'].items())
    assert doc['practice_cpu'] == practice['cpu']
    result = summarize(doc['rows'])
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())):prior.digest(p) for p in files}
    result['cpu'] = doc['cpu'] + practice['cpu'] + prior.cpu()
    with (ROOT/'results.json').open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(result['gates'], result['decision'], result['cpu'])


if __name__ == '__main__':
    main()
