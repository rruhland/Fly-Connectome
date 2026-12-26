"""CL1546. Verify active commands and quantify overlap with public Desk marks."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from . import desk_span as run, stopping_play_score as original, release_learning_inward_score as optics
from .desk_span import ROOT, PLAYERS, job, mode
from .stopping_play_score import audit, score, timing

VARIED = PLAYERS[1:]


def group(g, clock, receipts):
    arms, checks, measures = {}, {}, {}
    for player in PLAYERS:
        with run.config(player):
            rows = arms[player] = original.read(g, clock, mode(player))
            checks[player] = original.verify(rows, g, clock, mode(player))
        for r, frames in zip(rows, receipts[player], strict=True):
            timing.verify(r, frames, clock)
        measures[player] = {r['seed']: optics.optics.measure(optics.optics.lens.sim_marks(r['detections']))
                            for r in rows[:-1]}
    results = []
    for i, j in enumerate(job.OFFERS):
        panel = {k:arms[k][i] for k in VARIED}
        detail = original.combine(panel, j)
        reference = panel['instant']
        fixed = arms['constant'][i]
        assert reference['seed']==fixed['seed'] and reference['release_z']==fixed['release_z']
        if j == 0:
            for k in ('x','cue','warm','idle','prefix'):
                assert reference[k]==fixed[k]
            for a,b in zip(reference['trace'], fixed['trace']):
                if j==0 and a['obs']['now'] < reference['contacts'][0]['time']-1.e-8:
                    assert a['obs']==b['obs'] and a['issued']==b['issued']
            assert reference['contacts'][0]['time']==fixed['contacts'][0]['time']
        shared = audit.interval(reference) & audit.interval(panel['base'])
        detail['paired'] = {m:audit.movement(panel[m],shared) for m in ('instant','base')}
        detail.update(g=g, constant=original.grade(fixed), style='held' if j==8 else 'inward')
        for k, r in [('constant',fixed),*panel.items()]:
            end = next((t['obs']['now'] for t in r['trace'] if t['stopped']),float('inf'))
            detail[k]['ordinary'] = sum(h['time']<end for h in r['contacts'])
        results.append(detail)
    return checks, results, measures


def match(real, marks):
    report = optics.matching(real, marks)
    tight = {}
    for k, links in report['links'].items():
        tight[k] = [seed for seed in links if abs(real[k]['first_ms']-marks[seed]['first_ms'])<=32+1.e-8]
    report.update(timed=tight, with_delay=sum(map(bool, tight.values())),
                  distinct=len(set(s for v in report['links'].values() for s in v)))
    return report


def screen(a, b):
    return (b['neighbors'] >= 4 and b['neighbors'] >= a['neighbors']+2 and
            any(b['links'][k] for k in (55, 56, 57)))


def panel(clock, real, batches):
    proof, records, labels = [], [], {k:{} for k in PLAYERS}
    for g, batch in enumerate(batches):
        checks, rows, marks = group(g, clock, batch['receipts'][clock])
        proof.append(checks)
        records.extend(rows)
        for k in labels:
            labels[k].update(marks[k])
        print(g,clock,checks,flush=True)
    matches = {k:match(real, values) for k, values in labels.items()}
    with patch.object(original,'MODES',VARIED):
        stats = {m:original.grade_all(records,m) for m in VARIED}
    for m in PLAYERS:
        active = [r for r in records if r['level'] is not None]
        z = stats.setdefault(m, {})
        z.update(ordinary=sum(r[m]['ordinary'] for r in active),
                 total=sum(r[m]['hits'] for r in active), denied=sum(not r[m]['active'] for r in active),
                 levels={str(level):sum(r[m]['hits'] for r in active if (.62 if m=='constant' else
                         r['level'])==level) for level in (.46,.62,.69)})
        assert not any(r[m]['invalid'] or r[m]['post_expiry'] or
                       (r['level'] is None and r[m]['active']) for r in records)
        print(m,matches[m]['neighbors'],matches[m]['with_delay'],z['total'],z['ordinary'],flush=True)
    return dict(rows=records, proof=proof, marks=labels, matches=matches, stats=stats,
                retain=screen(matches['constant'], matches['instant']))


def main():
    eye = optics.optics
    source = eye.lens.DESK
    raw = subprocess.check_output(['git', 'show', source])
    real = {r['seed']:r['observed'] for r in eye.compare(raw)}
    assert len(real) == 8 and all(real.values())
    prior = job.ROOT/'results.json'
    files = [Path(__file__),prior]
    files.extend(Path(x.__file__) for x in (run, original, score, audit, audit.motion, original.replay,
          original.bound, original.law, original.law.response, timing, optics, eye, eye.cover, eye.lens))
    for f,h in json.loads(prior.read_bytes())['pins'].items():
        if f.startswith('scripts/'):
            assert job.base.digest(f)==h
            files.append(Path(f))
    batches = []
    for g in range(4):
        p = ROOT/f'cost-{g}.json'
        files.append(p)
        batch = json.loads(p.read_bytes())
        batches.append(batch)
        for f,h in batch['pins'].items():
            assert job.base.digest(f)==h
            files.append(Path(f))
    result = {c:panel(c,real,batches) for c in job.CLOCKS}
    pins = job.law.source.pins(files)
    pins[source] = sha256(raw).hexdigest()
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(real=real, panels=result, retain=all(v['retain'] for v in result.values()),
                       pins=pins, generation=sum(b['cpu'] for b in batches), audit=job.base.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
