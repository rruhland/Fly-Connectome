"""CL1810 follow-up. Set a per-drop blur floor from six visible measurements."""
from pathlib import Path

from . import wrist_stabilize_score as score
from .wrist_stabilize_score import ROOT, observer, primary, replay, transfer, old

LOCK = '3a4d0ff9c35273690c5eb25b15f32afff25e1fda7d3ea54490fa2b5a3fa6a8ac'
MODES = ('tilt', 'pixels', 'single', 'rest')


def reference(history):
    if len(history) < 6:
        return
    marks = [m for m in history[:6] if m.mark]
    if len(marks) < 4:
        return
    hold = observer.line.pause([dict(genuine=f.public()) for f in history[:6]])
    r = float(hold[2])
    extents = [m.extent or 0. for m in marks]
    return r, dict(tilt=observer.MIN_STREAK*r, pixels=2., single=extents[0]+2., rest=max(extents)+2.)


def assess(history, sample, read):
    base = observer.evaluate(history, sample, read)
    if base is None:
        return
    radius, levels = reference(history)
    earlier = next(f for f in reversed(history) if f.mark)
    dx, dy = [(sample.mark[i]-earlier.mark[i])/radius for i in (0, 1)]
    errors, accepted = {}, []
    for mode, limit in levels.items():
        slopes = [(x.slope if x.slope is not None and (x.extent or 0.)>=limit
                   else base['prior']) for x in (earlier, sample)]
        errors[mode] = abs(dx-.5*sum(slopes)*dy)
        if (base['speed'] >= observer.MIN_SPEED and (sample.extent or 0.) >= limit and
                errors[mode] <= observer.TOLERANCE):
            accepted.append(mode)
    assert ('tilt' in accepted) == observer.passes(base, 'tilt')
    return dict(accepted=accepted, error=errors, floor=levels)


def watch(packets, judge=assess):
    history = []
    for read, t, choices in packets:
        if t is None or (history and t <= history[-1].stamp):
            yield {}
            continue
        items = {k: observer.Sample.read(t, z) for k, z in choices.items()}
        yield {k: judge(history, item, read) for k, item in items.items()}
        history.append(items['genuine'])


def attach(ref, checks):
    assert set(ref['checks']) == set(checks)
    for k in checks:
        assert observer.passes(ref['checks'][k], 'tilt') == observer.passes(checks[k], 'tilt')
    return dict(ref, checks=checks)


def cases(main, files, judge=assess):
    primary_rows = {(r['seed'], r['j'], r['angle'], r['age']):r for r in main['primary']}
    desk_rows = {(r['seed'], r['j'], r['angle']):r for r in main['desk']}
    left, right = [], []
    for i in range(28):
        src = ROOT/f'images-{i}.json.gz'
        trace = replay.SOURCE/f'{replay.role(i)}-{i}.json.gz'
        files.extend((src, trace))
        images = score.checked(src)
        original, = replay.load(trace)
        end = next(j for j, d in enumerate(original['detections']) if d['gate']['stamp'] >= .200)+3
        for angle in map(int, images['frames']):
            for age in old.AGES:
                packets = score.ordinary_packets(original['detections'][:end], images['frames'], angle, age)
                for j, decisions in enumerate(list(watch(packets, judge))[-3:]):
                    left.append(attach(primary_rows[images['seed'], j, angle, age], decisions))
    for i in range(8):
        src = ROOT/f'transfer-{i}.json.gz'
        side = transfer.source.scene.ROOT/f'panel-{i}.json.gz'
        files.extend((src, side))
        d, s = score.checked(src), score.checked(side)
        for item, panel in zip(d['rows'], s['rows'], strict=True):
            for angle in transfer.ANGLES:
                packets = score.transfer_packets(item['series'], panel, angle)
                for j, decisions in enumerate(list(watch(packets, judge))[-2:]):
                    right.append(attach(desk_rows[item['seed'], j, angle], decisions))
    assert len(primary_rows)==len(left) and len(desk_rows)==len(right)
    return left, right


def summary(left, right):
    primary_stats, secondary_stats = {}, {}
    for age in old.AGES:
        p = primary_stats[age] = {}
        for angle in (0, *primary.turns.TURNS):
            rows = [r for r in left if r['age']==age and r['angle']==angle]
            p[str(angle)] = {k:score.main_summary(rows, k) for k in MODES}
    for angle in transfer.ANGLES:
        rows = [r for r in right if r['angle']==angle]
        p = secondary_stats[str(angle)] = {}
        for k in MODES:
            p[k] = score.other_summary(rows, k)
            last = [r for r in rows if r['seed']>=1804260 and r['correct'] and score.accepts(r,k)]
            p[k].update(last=len(last), last_early=sum(x['lead']>0. for x in last))
    return dict(primary=primary_stats, desk=secondary_stats)


def compute():
    plan = ROOT/'REST.md'
    assert replay.digest(plan) == LOCK
    previous = ROOT/'results.json.gz'
    data = score.checked(previous)
    files = [plan, previous, Path(__file__), Path(score.__file__), Path(observer.__file__)]
    left, right = cases(data, files)
    stats = summary(left, right)
    return dict(primary=left, desk=right, stats=stats, pins=replay.pin(files))


if __name__ == '__main__':
    start = replay.cpu()
    path = ROOT/'rest.json.gz'
    output = compute()
    output['cpu'] = replay.load(path)['cpu'] if path.exists() else replay.cpu()-start
    replay.archive(path, output)
    for a, stats in output['stats']['desk'].items():
        print(a, {k:(r['first'], r['stationary'], r['holds']) for k, r in stats.items()})
    print('CPU seconds', round(output['cpu'], 2))
