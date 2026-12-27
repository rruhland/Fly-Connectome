"""CL1808. Passive wrist checks on ordinary historical trajectories. No simulator imports."""
from pathlib import Path
import json

import numpy as np

from . import gripper_line as line, side_mass, wrist_motion_check_images as images
from .wrist_motion_check_images import ROOT, KINDS, AGES, replay

MIX = Path('artifacts/cl1792_side_mix')
PLAY = Path('artifacts/cl1794_side_play')
ROLES = ('vertical', 'local')
READERS = ('color', 'area')


def observation(stamp, item):
    return dict(stamp=stamp, mark=item['mark'], extent=item['extent'])


def watch(deliveries):
    """Only clock and measured locations. Consume the genuine image after all forks."""
    history = []
    for read, stamp, candidates in deliveries:
        fresh = stamp is not None and (not history or history[-1]['stamp'] < stamp)
        if not fresh:
            yield dict(wrist=stamp, fresh=False, decisions={})
            continue
        assert stamp <= read and 'genuine' in candidates
        hold = line.pause([dict(genuine=f) for f in history[:6]]) if len(history) >= 6 else None
        decisions = {}
        for role in ROLES:
            slope = line.line(hold, history, [], role)
            exams = {k: line.check(observation(stamp, item), history, hold, slope, read)
                     for k, item in candidates.items()}
            for streak in (False, True):
                accepted = [k for k, result in exams.items() if line.accept(result, streak)]
                decisions[role + ('-streak' if streak else '')] = accepted
            if role == 'local':
                local = dict(slope=slope, exams=exams)
        yield dict(wrist=stamp, fresh=True, decisions=decisions, **local)
        history.append(observation(stamp, candidates['genuine']))


def paired(clip, readings, age):
    """Ignore unpaired wrist frames, even if a rendered image exists."""
    for d in clip:
        stamp = None if d['wrist'] is None else d['wrist']['stamp']
        found = {} if stamp is None else readings[stamp][age]['found']
        yield d['gate']['read'], stamp, found


def side_marks(frame, memory):
    assert frame['stamp'] == memory['t']
    marks = {k: v['answers']['learn']['mark'] for k, v in frame['evidence'].items()}
    assert marks.keys() == set(KINDS)
    all_found = [k for k in KINDS if marks[k] is not None]
    area = [k for k in all_found if side_mass.consistent(marks[k], frame['radius'], memory['area'])]
    return dict(color=all_found, area=area)


def verify_moving(old, active, checks, frames):
    """Identify actual first changes with an identical earlier control and sensory history."""
    marks = checks['moving']['marks']
    if not marks:
        assert active == old
        return []
    assert checks['original']['n'] == 0 and checks['moving']['summary']['n'] == 2
    for m in marks:
        stamp = m['stamp']
        j = next(j for j, d in enumerate(old['detections']) if d['gate']['stamp'] == stamp)
        d, revised = old['detections'][j], active['detections'][j]
        assert d['gate']['read'] == m['received'] == revised['gate']['read']
        assert d['ball'] is None and revised['ball'] == m['measured']
        assert d['wrist'] == revised['wrist']
        record = next(x for x in frames if x['stamp'] == stamp)
        assert record['raw'] is None and not record['removed']
        assert record['evidence']['genuine']['answers']['learn']['mark'] == m['data']['mark']
        assert m['data']['mark']['center'] == m['measured'][:2]
        if m is marks[0]:
            t = next(t for t, x in enumerate(old['trace']) if x['obs']['now'] == m['received'])
            assert old['trace'][:t] == active['trace'][:t]
            assert old['detections'][:j] == active['detections'][:j]
            assert old['trace'][t]['obs']['hand'] == active['trace'][t]['obs']['hand']
            assert t and old['trace'][t-1]['started'] and not old['trace'][t-1]['stopped']
    return [m['stamp'] for m in marks]


def pose_change(rest, now):
    mm = 1000 * np.linalg.norm(np.subtract(rest['eye'], now['eye']))
    rot = np.array(now['axes']) @ np.array(rest['axes']).T
    degrees = np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2, -1, 1)))
    return dict(mm=float(mm), degrees=float(degrees))


def grade(i, files):
    role = replay.role(i)
    record = f'{role}-{i}.json.gz'
    sources = [ROOT/f'images-{i}.json.gz', replay.SOURCE/record, MIX/f'replay-{i}.json',
               side_mass.ROOT/f'areas-{i}.json', PLAY/f'checks-{4*(i//4)}.json.gz', PLAY/'moving'/record]
    files.extend(sources)
    view, (old,), mix, areas, book, (active,) = [
        replay.load(p) if p.suffix == '.gz' else json.loads(p.read_bytes()) for p in sources]
    for data in (view, mix, areas, book):
        assert replay.pin(map(Path, data['pins'])) == data['pins']
    checks = book['rows'][i % 4]
    assert view['seed'] == old['seed'] == mix['seed'] == checks['seed'] == active['seed'] == 178401+i
    readings = {o['stamp']: o for o in view['series']}
    end = next(j for j, d in enumerate(old['detections']) if d['gate']['stamp'] >= .200) + 3
    clip = old['detections'][:end]
    hands = {t['obs']['now']: t['obs']['hand'] for t in old['trace']}
    assert all(not d['wrist'] or d['wrist'] in hands[d['gate']['read']] for d in clip)
    first = next(d['wrist']['stamp'] for d in clip if d['wrist'])
    predictions = {age: list(watch(paired(clip, readings, age)))[-3:] for age in AGES}

    # Only the grader joins side marks, history interventions, physics and pose.
    replacements = verify_moving(old, active, checks, mix['records'])
    hit = old['contacts'][0]['time'] if old['contacts'] else None
    stop = next((t['obs']['now'] for t in old['trace'] if t['stopped']), None)
    result = []
    for j, (d, frame, memory) in enumerate(zip(clip[-3:], mix['records'], areas['records'], strict=True)):
        stamp, read = d['gate']['stamp'], d['gate']['read']
        assert stamp == frame['stamp'] and d['ball'] == frame['ball']
        assert d['ball'] == (None if frame['removed'] else frame['raw'])
        group = ('hold' if i >= 24 else 'omitted' if frame['removed'] else
                 'blank' if frame['raw'] is None else 'present')
        slots = side_marks(frame, memory)
        if group == 'blank':
            mark = frame['evidence']['genuine']['answers']['learn']['mark']
            assert stamp in replacements and 'genuine' in slots['area']
            assert np.linalg.norm(np.subtract(mark['center'], frame['truth'])) <= .5 * frame['radius']
        for age in AGES:
            p = predictions[age][j]
            optical = {}
            if p['wrist'] is not None:
                current = readings[p['wrist']][age]
                assert set(current['found']) == set(KINDS)
                optical = dict(midpoint=current['midpoint'], **pose_change(readings[first][age], current))
            result.append(dict(seed=view['seed'], j=j, group=group, stamp=stamp, read=read,
                               age=age, rescue=stamp in replacements[:1], hit=hit, stop=stop,
                               side=slots, **optical, **p))
    return result, view['cpu']


def summarize(rows, role, reader):
    def yes(r):
        return r['decisions'].get(role, [])
    kept = [r for r in rows if 'genuine' in yes(r)]
    joint = [r for r in kept if 'genuine' in r['side'][reader]]
    return dict(n=len(rows), fresh=sum(r['fresh'] for r in rows), matches=len(kept),
                proposals=sum('genuine' in r['side'][reader] for r in rows), joint=len(joint),
                early=sum(r['hit'] is not None and r['read'] < r['hit'] for r in joint),
                before_stop=sum(r['stop'] is None or r['read'] < r['stop'] for r in joint),
                exposed_early=sum(r['hit'] is not None and r['midpoint'] < r['hit'] for r in joint),
                kept=[[r['seed'], r['j']] for r in joint],
                wrist_only={k: sum(k in yes(r) for r in rows) for k in KINDS[1:]},
                proposed={k: sum(k in r['side'][reader] for r in rows) for k in KINDS[1:]},
                coherent={k: sum(k in r['side'][reader] and k in yes(r) for r in rows)
                          for k in KINDS[1:]},
                side_only={k: sum(k in r['side'][reader] for r in kept) for k in KINDS[1:]})


def report(data):
    assert sum(r['rescue'] for r in data) == 6
    groups = {g: [r for r in data if r['group'] == g] for g in ('hold', 'omitted', 'blank', 'present')}
    groups['first'] = [r for r in data if r['rescue']]
    groups['later'] = [r for r in groups['blank'] if not r['rescue']]
    assert [len(rows) for rows in groups.values()] == [12, 12, 8, 52, 6, 2]
    out = {}
    for reader in READERS:
        out[reader] = {}
        for mode in ROLES:
            for key in (mode, mode+'-streak'):
                out[reader][key] = {g: summarize(rows, key, reader) for g, rows in groups.items()}
    local = out['color']['local']
    out['passes'] = (local['first']['joint'] >= 5 and local['blank']['joint'] >= 6 and
                     len({(seed-178401)//4 for seed, _ in local['first']['kept']}) == 2 and
                     not sum(local['blank']['coherent'].values()) and not local['hold']['matches'])
    return out


def run():
    start = replay.cpu()
    files = [ROOT/'PROTOCOL.md', *(Path(m.__file__) for m in (line, side_mass, images, replay)),
             Path(__file__)]
    rows = []
    total = 0.
    for i in range(28):
        events, seconds = grade(i, files)
        rows.extend(events)
        total += seconds
    summaries = {age: report([r for r in rows if r['age'] == age]) for age in AGES}
    pins = replay.pin(files)
    result = ROOT/'results.json.gz'
    seconds = total + replay.cpu()-start
    if result.exists():
        seconds = replay.load(result)['cpu']
    replay.archive(result, dict(rows=rows, stats=summaries, cpu=seconds, pins=pins))
    for age, stats in summaries.items():
        p = stats['color']['local']
        print(age, stats['passes'], p['first']['joint'], p['blank']['joint'], p['blank']['coherent'])
    print('CPU seconds', round(seconds, 2))


if __name__ == '__main__':
    run()
