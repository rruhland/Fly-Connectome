"""CL757. Evaluator-only fixed-write replay of the lost CL753 single-stress pairs."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time

from . import exposure_play as play, first_repeat, repeat_settling as cl753
from .exposure_score import active

ROOT = Path('artifacts/cl757_flex_intervention')


def sources():
    """Check both halves of CL753, including the original CL751 trajectories."""
    report = json.loads((cl753.ROOT/'results.json').read_text())
    lost = report['effects']['single']['pair']['lost']
    hashes, rows = {}, {}
    for root in (cl753.previous.ROOT, cl753.ROOT):
        expected = json.loads((root/'results.json').read_text())['hashes']
        for i in range(4):
            path = root/f'part-{i}.json.gz'
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
            assert hashes[str(path)] == expected[str(path)]
            for r in play.read(path):
                if r['role'] == 'center' and r.get('kind', 'single') == 'single' and r['seed'] in lost:
                    key = r['seed'], r['flex']
                    assert key not in rows
                    rows[key] = r
    assert len(rows) == 2*len(lost)
    return [(rows[s, False], rows[s, True]) for s in lost], hashes


def replay(row, step):
    """One saved reference stream drives both collision worlds. No policy reruns."""
    worlds = []
    for flex in (False, True):
        rig, _ = first_repeat.rig_for(row['mode'], flex)
        w = play.desk.World(rig, row['seed'], 'drop')
        w.flex.omega *= 1.27 if row['swap'] else 1.
        worlds.append(w)
    init = dict(sign=row['sign'], swap=row['swap'])
    for j, t in enumerate(row['trace']):
        out = step(init if j == 0 else None, t['issued'])
        assert t['i'] == j-15 and t['measured'] == out['measured']
        for w in worlds:
            w.advance(t['i'], out['steps'])
        # A later contact or termination closes the third rise on each blade.
        if all(len(w.hits) >= 4 or w.end for w in worlds):
            break
    assert all(len(w.hits) >= 3 and (len(w.hits) >= 4 or w.end) for w in worlds)
    assert worlds[row['flex']].hits[:3] == row['contacts'][:3]
    return worlds


def translation(world, time):
    """Face center velocity projected on the current normal, in mm/s."""
    k = world.times.index(time)
    a, b = world.frames[k-1:k+1]
    dt = world.times[k]-world.times[k-1]
    face = world.rig.face
    return float(1000*((face(b)-face(a)) @ b.rotation[:, 2])/dt)


def strike(world):
    h = world.hits[2]
    return dict(time_s=h['time'], local_mm_s=float(1000*h['speed']), rise_mm=float(1000*h['rise']),
                active=bool(active(h)), pair=all(active(x) for x in world.hits[1:3]))


def effects(v, local):
    """Change commands, evaluation time and blade in order, then account for rotation."""
    a, b, c, d = (v[k] for k in ('original', 'commands', 'earlier', 'bent'))
    return dict(commands=b-a, earlier=c-b, bending=d-c, angular=local-(d-a), total=local,
                bending_first=v['bent_later']-b, earlier_after_bending=d-v['bent_later'])


def compare(rigid, flex, step):
    assert all(rigid[k] == flex[k] for k in ('seed', 'sign', 'swap', 'mode'))
    rr, rf = replay(rigid, step)
    fr, ff = replay(flex, step)
    hits = dict(rr=strike(rr), rf=strike(rf), fr=strike(fr), ff=strike(ff))
    tr, tf = hits['rr']['time_s'], hits['ff']['time_s']
    assert hits['rr']['pair'] and not hits['ff']['pair'] and tf < tr
    # The blade never affects joint motion. The base of ff at tf is fr at tf,
    # even though the third contact on fr can occur at a different time.
    v = dict(original=translation(rr, tr), commands=translation(fr, tr),
             earlier=translation(fr, tf), bent=translation(ff, tf), bent_later=translation(ff, tr))
    change = effects(v, hits['ff']['local_mm_s']-hits['rr']['local_mm_s'])
    return dict(seed=rigid['seed'], sign=rigid['sign'], swap=rigid['swap'], mode=rigid['mode'],
                hits=hits, delta_ms=1000*(tf-tr), translation_mm_s=v, effect_mm_s=change)


def summarize(rows):
    def speed(values):
        return dict(median=median(values), above_50=sum(v > 50 for v in values))

    def summarize_hit(k):
        hits = [r['hits'][k] for r in rows]
        return dict(**speed([h['local_mm_s'] for h in hits]), active=sum(h['active'] for h in hits),
                    pair=sum(h['pair'] for h in hits))

    trans = {k: speed([r['translation_mm_s'][k] for r in rows]) for k in rows[0]['translation_mm_s']}
    changes = {k: [r['effect_mm_s'][k] for r in rows] for k in rows[0]['effect_mm_s']}
    return dict(n=len(rows), median_delta_ms=median(r['delta_ms'] for r in rows),
                local_mm_s={k: summarize_hit(k) for k in rows[0]['hits']}, translation_mm_s=trans,
                effect_mm_s={k: dict(mean=mean(v), median=median(v)) for k, v in changes.items()})


def main():
    start = process_time()
    pairs, hashes = sources()
    with play.engine('crossing_room') as step:
        rows = [compare(r, f, step) for r, f in pairs]
    data = dict(scores=summarize(rows), hashes=hashes, records=rows)
    (ROOT/'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(json.dumps(data['scores'], indent=2))
    print('Python CPU', process_time()-start)


if __name__ == '__main__':
    main()
