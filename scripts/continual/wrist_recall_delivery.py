"""CL1779 audit extension. Reconstruct causal preparation alternatives on the same body."""
import gzip
import json
from math import dist, sqrt
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
from statistics import mean, median
import subprocess
from time import process_time

from . import posture_evidence as sensor
from .wrist_recall import Associations
from .wrist_recall_score import ROOT, digest

SCRIPTS = Path("scripts/continual")
SCALE = ROOT.parent/"cl1417_wrist_prior/results.json"
OLD = ROOT.parent/"cl1749_remount_response"
MODES = ('recall', 'pool', 'wrong', 'empty', 'local')


def evidence(rows, scales):
    def observation(row):
        prep = row['prefix']['prep'][-1]
        proof = sensor.evidence(row['detections'], row['leveling'], prep['issued'][1:4],
                                prep['encoder'][1:4], row['cue']['previous'])
        key = Associations(scales).key(row['x']['wrist'])
        bias = proof['blade']
        if bias is not None:
            bias -= proof['encoder']+proof['anchor']
        return dict(proof, bias=bias, key=key)
    return [observation(row) for row in rows]


def alternatives(lessons, key, anchor, previous):
    def near(x):
        return key is not None and x['key'] is not None and dist(key, x['key']) <= 1.

    def value(mode):
        shared = lessons if mode != 'local' else [x for x in lessons if near(x)]
        gain = (1+sum(x['command']*x['encoder'] for x in shared))/(1+sum(x['command']**2 for x in shared))
        gain = min(1.35, max(.65, gain))
        vertical = [x['vertical'] for x in shared if x['vertical'] is not None]
        def keep(x):
            if mode in ('pool', 'empty'):
                return mode == 'pool'
            return (x['key'] is not None and key is not None and near(x) == (mode != 'wrong'))
        biases = [x['bias'] for x in lessons if x['bias'] is not None and keep(x)]
        n = min(len(vertical), len(biases))
        desired = 0.
        if n:
            raw = (anchor+median(biases)-median(vertical))/gain-anchor
            sigma = sqrt(.04+.16/n)
            desired = raw*raw**2/(raw**2+sigma**2)
        bounded = min(1.5, max(-1.5, min(previous+.8, max(previous-.8, desired))))
        return dict(support=n, gain=gain, desired=desired, shift=bounded)

    return {k: value(k) for k in MODES}


def run(directory, owner, group, files):
    path = directory/f'{owner}-{group}.json.gz'
    index = directory/f'cost-{owner}-{group}.json'
    files.extend([path, index])
    data = json.loads(index.read_bytes())
    assert digest(path) == data['pins'][str(path)]
    rows = json.loads(gzip.decompress(path.read_bytes()))
    result, prefixes, commands = [], [], []
    scales = tuple(json.loads(SCALE.read_bytes())['models'][-1]['scale'])
    for j, row in enumerate(rows[:6]):
        commands.extend(t['issued'] for t in row['warm']+row['idle'])
        if j in (4, 5):
            anchor = row['cue']['previous']
            m = alternatives(evidence(rows[:j], scales), Associations(scales).key(row['x']['wrist']),
                             anchor, rows[j-1]['cue']['shift'])
            expected = m['pool' if owner == 'learn' else owner]['shift']
            assert abs(expected-row['cue']['shift']) < 1.e-10
            estimates = [row['cue']['estimate']]+[anchor+s['shift'] for s in m.values()]
            prefixes.append(dict(commands=commands.copy(), estimates=estimates))
            result.append(dict(seed=row['seed'], owner=owner, group=group, offer=j, controls=m))
        commands.extend(t['issued'] for t in row['prefix']['prep']+row['trace'])

    inputs = dict(curves=data['curves'], prefixes=prefixes, sign=rows[0]['sign'], alternate=bool(group%2))
    trials = json.loads(subprocess.check_output(['node', SCRIPTS/'wrist_recall_delivery.cjs'],
                        input=json.dumps(inputs, allow_nan=False), text=True))
    for record, (donor, *variants) in zip(result, trials, strict=True):
        row = rows[record['offer']]
        for tick, ref in zip(donor, row['prefix']['prep'], strict=True):
            assert all(tick[k] == ref[k] for k in tick)
        movements = dict(zip(MODES, variants, strict=True))
        for k, movement in movements.items():
            diff = next((i for i, (a, b) in enumerate(zip(movement, movements['recall'], strict=True))
                         if a['issued'] != b['issued']), None)
            tilt = row['angle']+sum(movement[-1]['encoder'][1:4])
            record['controls'][k].update(tilt=tilt, first_difference=diff, origin=movement[-1]['issued'])
    return result


def summarize(rows):
    def report(k):
        values = [r['controls'][k] for r in rows]
        ref = [r['controls']['recall'] for r in rows]
        def changes(field):
            return sum(abs(a[field]-b[field]) > 1.e-10 for a, b in zip(values, ref, strict=True))
        return dict(tilt=mean(abs(v['tilt']) for v in values), changed_proposal=changes('desired'),
                    changed_shift=changes('shift'), changed_command=sum(v['first_difference'] is not None
                    for v in values), changed_tilt=changes('tilt'))
    return {k: report(k) for k in MODES}


def main():
    files = [ROOT/'DELIVERY.md', SCALE, SCRIPTS/'wrist_recall_delivery.py', SCRIPTS/'wrist_recall.py',
             SCRIPTS/'posture_evidence.py', SCRIPTS/'resting_pitch.py', SCRIPTS/'wrist_recall_score.py']
    files.extend(SCRIPTS/f'{k}.cjs' for k in ('wrist_recall_delivery', 'remount_play', 'return_motion',
                 'plant_switch', 'recall_plant', 'recorded_motion', 'lag_probe', 'execution_memory'))
    groups = {}
    for source, mode, count in ((ROOT, 'recall', 3), (OLD, 'learn', 4)):
        rows = [r for g in range(count) for r in run(source, mode, g, files)]
        groups[mode] = dict(rows=rows, both=summarize(rows), first=summarize(rows[::2]))
    usage = getrusage(RUSAGE_CHILDREN)
    report = dict(groups=groups, cpu=process_time()+usage.ru_utime+usage.ru_stime,
                  pins={str(path): digest(path) for path in files})
    with (ROOT/'delivery.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Delivery check', report['cpu'])


if __name__ == '__main__':
    main()
