"""CL018. Replay matched prefixes, resume every censored trial, verify full records."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import compact_switch as s
from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl018_compact_endurance')
PLAN = ROOT/'PROTOCOL.md'
CAP = 720


def extend(study, w, data):
    from scripts.experimental.tt1061_wrist_bounce import _sight
    t = data['trial']
    w.reset(t['seed'])
    actor, command, ramp = s.policy(study, data['limits'], data['role'])
    for (q, ref, sight), u in zip(data['history'], t['actions'], strict=True):
        np.testing.assert_array_equal(w.arena.joints, q)
        np.testing.assert_array_equal(w.arena.data.ctrl[w._axes], ref)
        predicted = command(np.array(q), np.array(ref), sight)
        np.testing.assert_array_equal(predicted, u)
        w.step(predicted)
    assert w.record() == t and actor.bounce.state() == data['final']
    assert data['log'] == (ramp.log if ramp else [])
    extra, rgb = [], sha256()
    if t['reason'] is None:
        for _ in range(t['ticks'], CAP):
            image = w.rgb()['wrist']
            rgb.update(image.tobytes())
            sight = _sight(image)
            x = None if sight is None else [*sight.center, float(sight.radius)]
            q = w.arena.joints.copy()
            ref = w.arena.data.ctrl[w._axes].copy()
            extra.append([q.tolist(), ref.tolist(), x])
            if w.step(command(q, ref, x)):
                break
    out = dict(trial=w.record(), history=extra, rgb=rgb.hexdigest(), final=actor.bounce.state())
    s.reissue(study, data | out | {'history':data['history']+extra})
    return out


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study, tt1063_bounce_replay as audit
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from scripts.experimental.tt4_transfer_trial import _write
    start = process_time()
    protocol = read(s.PLAN)
    seed, shift = protocol['jobs'][slot]
    with longer_neck():
        guard = audit.audit_cad()
    for panel, physics in (('native', {}), ('shift', shift)):
        with longer_neck():
            w = WristWorld(physics=physics, view='wrist')
            other = WristWorld(physics=physics, view='wrist')
        with closing(w), closing(other):
            for role in protocol['roles']:
                path = s.ROOT/f'{panel}-{slot}-{role}.json.gz'
                dst = ROOT/path.name
                data = read(path)
                assert data['plan'] == digest(s.PLAN) and data['trial']['seed'] == seed
                if dst.exists():
                    saved = read(dst)
                    assert saved['plan'] == digest(PLAN) and saved['source'] == digest(path)
                    continue
                out = extend(study, w, data)
                proof = s.base.verify(other, out['trial'], guard, audit)
                _write(dst, dict(**out, proof=proof, source=digest(path), plan=digest(PLAN)))
                print(panel, slot, role, out['trial']['reason'],
                      s.base.consecutive([x[0] for x in proof['verified']]),
                      round(process_time()-start, 2), flush=True)


def receipt(old, new):
    a, b = old['trial'], new['trial']
    assert all(a[k] == b[k] for k in ('seed', 'physics', 'view'))
    assert all(b['motor'][k] == v for k,v in a['motor'].items() if not k.startswith('max_measured_'))
    assert b['actions'][:a['ticks']] == a['actions']
    assert b['events'][:len(a['events'])] == a['events']
    verified = new['proof']['verified']
    earlier = old['proof']['verified']
    assert verified[:len(earlier)] == earlier
    assert b['ticks'] == len(b['actions']) == a['ticks'] + len(new['history'])
    assert b['ticks'] <= CAP and (b['reason'] or b['ticks'] == CAP)
    if a['reason']:
        assert a == b and new['final'] == old['final'] and earlier == verified
    else:
        assert len(new['history']) > 0
    assert s.feedback.first_flight(new) == s.feedback.first_flight(old)
    assert np.max(np.abs(b['actions'])) <= .35 and not np.any(np.asarray(b['actions'])[:, 5])
    assert new['proof']['blade_gripper_m'] > 0
    assert (new['final']['trials'] == 0) == (old['role'] == 'static')
    return dict(count=s.base.consecutive([i for i, _ in verified]), score=b['score'],
                ticks=b['ticks'], reason=b['reason'], updates=new['final']['trials'],
                extra=len(new['history']), clearance_mm=new['proof']['blade_gripper_m']*1000)


def report():
    protocol = read(s.PLAN)
    rows, panels = {}, {}
    pins = {str(p):digest(p) for p in (s.PLAN, PLAN, Path(__file__).relative_to(Path.cwd()))}
    for panel in ('native','shift'):
        rows[panel], panels[panel] = {}, {}
        for role in protocol['roles']:
            entries = []
            for slot, (seed, _) in enumerate(protocol['jobs']):
                path = ROOT/f'{panel}-{slot}-{role}.json.gz'
                old_path = s.ROOT/path.name
                old, new = read(old_path), read(path)
                assert old['plan'] == pins[str(s.PLAN)] and old['role'] == role
                assert old['trial']['seed'] == seed
                assert new['source'] == digest(old_path) and new['plan'] == pins[str(PLAN)]
                pins[str(path)] = digest(path)
                entries.append(receipt(old, new))
            rows[panel][role] = entries
            counts = [r['count'] for r in entries]
            panels[panel][role] = dict(counts=counts, thirties=sum(x>=30 for x in counts),
                                       survivors=sum(r['reason'] is None for r in entries))
    def gain(control, metric):
        return [p['ramp'][metric] - p[control][metric] for p in panels.values()]
    def advantage(control):
        gains = gain(control, 'thirties')
        return min(gains) >= 0 and sum(gains) >= 2
    all_rows = [r for p in rows.values() for v in p.values() for r in v]
    return dict(panels=panels, rows=rows, pins=pins,
                commands=sum(r['ticks'] for r in all_rows), extra=sum(r['extra'] for r in all_rows),
                continued=sum(bool(r['extra']) for r in all_rows),
                clearance_mm=min(r['clearance_mm'] for r in all_rows),
                updates=advantage('static') and min(p['ramp']['thirties'] for p in panels.values()) >= 3,
                ramp_over_fixed=advantage('three') and min(gain('three','survivors')) >= 0)


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        import json
        result = report()
        (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print({k:v for k,v in result.items() if k not in ('rows','pins')})
    else:
        run(int(sys.argv[1]))
