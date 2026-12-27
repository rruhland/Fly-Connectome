"""CL1810. Grade both moving-camera panels after independent public decisions."""
from pathlib import Path

import numpy as np

from . import wrist_stabilize as observer, wrist_stabilize_images as primary
from . import wrist_stabilize_transfer as transfer
from .wrist_stabilize_images import ROOT, replay, old, turns

PLAN = ROOT/'PROTOCOL.md'
MODES = observer.MODES
SHIFTS = ('left', 'right', 'near', 'far')


def replay_public(packets):
    """Branches are evaluated separately. Only actual measured centers teach."""
    history = []
    last_read = -np.inf
    for read, stamp, items in packets:
        if read < last_read:
            raise ValueError('Noncausal read order')
        last_read = read
        if stamp is None or (history and stamp <= history[-1].stamp):
            yield dict(fresh=False, wrist=stamp, read=read, checks={}, ms=None)
            continue
        samples = {k: observer.Sample.read(stamp, item) for k, item in items.items()}
        checks = {k: observer.evaluate(history, s, read) for k, s in samples.items()}
        yield dict(fresh=True, wrist=stamp, read=read, checks=checks,
                   ms=items['genuine']['ms'])
        history.append(samples['genuine'])


def ordinary_packets(clip, frames, angle, age):
    for d in clip:
        stamp = d['wrist']['stamp'] if d['wrist'] else None
        choices = {}
        if stamp is not None:
            t = str(stamp)
            choices = frames[str(angle)].get(t, {}).get(age, frames['0'][t][age])
        yield d['gate']['read'], stamp, choices


def transfer_packets(visits, side, angle):
    for view, row in zip(visits, side['stamps'], strict=True):
        # Early side images can have a deliberate omission. Wrist delivery continues.
        poll = side['fall']['poll']
        read = poll+np.ceil((row+.009-poll)*30.)/30.
        variants = view['variants']
        yield float(read), view['stamp'], variants.get(str(angle), variants['0'])


def checked(path):
    data = replay.load(path)
    assert replay.pin(map(Path, data['pins'])) == data['pins']
    return data


def get_old(files):
    docs = [old.ROOT/'results.json.gz', old.ROOT/'yaw.json.gz']
    files.extend(docs)
    results, yaw = map(checked, docs)
    labels = {(r['seed'], r['j'], r['age']):r for r in results['rows']}
    altered = {(r['seed'], r['j'], r['age'], r['angle']):r for r in yaw['rows']}
    return labels, altered


def ordinary(i, labels, altered, files):
    path = ROOT/f'images-{i}.json.gz'
    src = replay.SOURCE/f'{replay.role(i)}-{i}.json.gz'
    files.extend((path, src))
    samples = checked(path)
    original, = replay.load(src)
    seed = samples['seed']
    assert seed == original['seed'] == 178401+i
    end = next(j for j, d in enumerate(original['detections']) if d['gate']['stamp'] >= .200)+3
    clip = original['detections'][:end]
    rows = []
    for angle in ((0, *turns.TURNS) if i in primary.YAW else (0,)):
        for age in old.AGES:
            packets = ordinary_packets(clip, samples['frames'], angle, age)
            events = list(replay_public(packets))
            for j, row in enumerate(events[-3:]):
                r = labels[seed, j, age]
                assert (r['read'], r['wrist'], r['fresh']) == (row['read'], row['wrist'], row['fresh'])
                if not angle or (seed, j, age, angle) in altered:
                    ref = altered[seed, j, age, angle] if angle else r
                    keys = ('genuine','left','right') if angle else old.KINDS
                    for k in keys:
                        yes = observer.passes(row['checks'].get(k), 'line')
                        assert yes == (k in ref['decisions'].get('local', []))
                rows.append(dict(row, seed=seed, j=j, age=age, angle=angle, first=r['rescue'],
                                 group=r['group'], hit=r['hit'], stop=r['stop'], side=r['side']))
    return rows, samples['cpu']


def get_desk(files):
    path = transfer.source.scene.ROOT/'results.json.gz'
    old_path = transfer.source.ROOT/'results.json.gz'
    files.extend((path, old_path))
    return checked(path)['rows']['retrieve'], checked(old_path)['data']['local']


def desk(seq, labels, earlier, files):
    path = ROOT/f'transfer-{seq}.json.gz'
    side = transfer.source.scene.ROOT/f'panel-{seq}.json.gz'
    files.extend((path, side))
    data, source = checked(path), checked(side)
    rows = []
    for h, (item, panel) in enumerate(zip(data['rows'], source['rows'], strict=True)):
        for angle in transfer.ANGLES:
            packets = transfer_packets(item['series'], panel, angle)
            events = list(replay_public(packets))
            for j, row in enumerate(events[-2:]):
                i = seq*30+h*2+j
                s, prev = labels[i], earlier[i]
                t = panel['targets'][j]['genuine']['label']
                assert s['seed'] == prev['seed'] == item['seed'] and prev['j'] == s['j'] == j
                assert row['read'] == t['read'] and row['fresh']
                if not angle:
                    assert prev['match'] == observer.passes(row['checks']['genuine'], 'line')
                rows.append(dict(row, seed=item['seed'], j=j, angle=angle, lead=s['lead'],
                                 held=s['held'], blank=s['eligible'], correct=s['correct'],
                                 wrong=s['wrong'], false=s['false'], raw=s['raw_hits']))
    return rows, data['cpu']


def accepts(row, mode, kind='genuine'):
    return observer.passes(row['checks'].get(kind), mode)


def count(rows, mode, kinds):
    return sum(accepts(r, mode, k) for r in rows for k in kinds)


def key(r):
    return [r['seed'], r['j']]


def main_summary(rows, mode):
    blanks = [r for r in rows if r['group']=='blank']
    holds = [r for r in rows if r['group']=='hold']
    matched = [r for r in blanks if accepts(r, mode)]
    first = [r for r in matched if r['first']]
    assert len(blanks)==8 and len(holds)==12 and sum(r['first'] for r in blanks)==6
    assert all(set(r['side']['color'])=={'left','right','genuine'} and
               r['side']['area']==['genuine'] for r in blanks)
    return dict(first=len(first), total=len(matched), kept=list(map(key, matched)),
                early=sum(r['read'] < r['hit'] for r in matched),
                before_stop=sum(r['read'] < r['stop'] for r in matched),
                coherent=count(blanks, mode, ('left','right')), side_only=2*len(matched),
                small=count(blanks, mode, ('left20','right20')),
                stationary=count(blanks, mode, ('still',)), empty=count(blanks, mode, ('empty',)),
                holds=count(holds, mode, ('genuine',)),
                omitted=sum(r['group']=='omitted' and accepts(r, mode) for r in rows),
                present=sum(r['group']=='present' and accepts(r, mode) for r in rows))


def other_summary(rows, mode):
    shots = [r for r in rows if not r['held']]
    accepted = [r for r in shots if accepts(r, mode)]
    kept = [r for r in accepted if r['correct']]
    assert len(shots)==192 and len(rows)==240 and sum(r['correct'] for r in shots)==11
    return dict(first=len(kept), kept=list(map(key, kept)), total=len(accepted),
                wrong=sum(r['wrong'] for r in accepted),
                early=sum(r['lead'] > 0. for r in kept), blank=sum(r['blank'] for r in accepted),
                coherent=sum(count([r], mode, r['false']) for r in shots),
                side_only=sum(len(r['false']) for r in accepted),
                shifted=count(shots, mode, ('near','far')),
                stationary=count(shots, mode, ('still',)), empty=count(shots, mode, ('empty',)),
                holds=sum(r['held'] and accepts(r, mode) for r in rows))


def summarize(ordinary_rows, desk_rows):
    primary = {}
    for age in old.AGES:
        primary[age] = {}
        for angle in (0, *turns.TURNS):
            group = [r for r in ordinary_rows if r['age']==age and r['angle']==angle]
            primary[age][str(angle)] = {m:main_summary(group, m) for m in MODES}
    desk = {}
    for angle in transfer.ANGLES:
        group = [r for r in desk_rows if r['angle']==angle]
        desk[str(angle)] = {m:other_summary(group, m) for m in MODES}
    turning = [v for x in primary.values() for a, v in x.items() if a != '0']
    total = {m:sum(v[m]['first'] for v in turning) for m in MODES}
    all_views = [v['tilt'] for x in primary.values() for v in x.values()]
    passes = (all(x['0']['tilt']['first']==6 for x in primary.values()) and
              total['tilt']>=42 and total['tilt']-total['limited']>=8 and
              total['tilt']>total['step'] and
              not any(v['coherent'] or v['holds'] for v in all_views))
    moved = [x['tilt'] for x in desk.values()]
    transfers = all(v['first']>=8 and not (v['holds'] or v['coherent'] or v['wrong']) for v in moved)
    return dict(primary=primary, desk=desk, turns=total, passes=passes, transfers=transfers)


def compute():
    start = replay.cpu()
    assert replay.digest(PLAN) == primary.LOCK
    files = [Path(__file__), PLAN, *(Path(m.__file__) for m in
             (observer, observer.line, primary, transfer, primary.pixels, old, replay))]
    old_labels = get_old(files)
    new_labels = get_desk(files)
    seconds = 0.
    first, second = [], []
    for i in range(28):
        rows, cost = ordinary(i, *old_labels, files)
        first.extend(rows)
        seconds += cost
    for i in range(8):
        rows, cost = desk(i, *new_labels, files)
        second.extend(rows)
        seconds += cost
    data = dict(primary=first, desk=second, stats=summarize(first, second), pins=replay.pin(files))
    return data, seconds+replay.cpu()-start


if __name__ == '__main__':
    output = ROOT/'results.json.gz'
    data, seconds = compute()
    data['cpu'] = replay.load(output)['cpu'] if output.exists() else seconds
    replay.archive(output, data)
    print(data['stats']['turns'], data['stats']['passes'], data['stats']['transfers'])
    print('CPU seconds', round(data['cpu'], 2))
