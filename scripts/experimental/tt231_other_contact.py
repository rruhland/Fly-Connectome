"""Public other-body collision-law feasibility; no partner state is a teacher.

The optional acquisition replays fixed actual commands, and stores only RGB,
clock, and own encoders in its learning NPZ. Referee parity stays in a separate
receipt. Its cached high-rate RGB ball centers may be joined only after parity.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt231_other_contact')
PLAN = ROOT / 'protocol.json'
SOURCE = Path('artifacts/tt42/learning-48.json.gz')
BALLS = Path('artifacts/tt75/contact-learning/practice120.npz')
RECEIPT = ROOT / 'acquisition.json'


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    source = _read(SOURCE)
    files = [Path(__file__), SOURCE, BALLS,
             Path('artifacts/tt75/contact-learning/practice120.json.gz'),
             Path('scripts/experimental/tt54_training_speedups.py'),
             Path('scripts/experimental/tt57_visual_intent.py')]
    spec = dict(schema='tt231_other_visual_contact_v1',
                sources={str(p): _hash(p) for p in files},
                cards=source['cards'][:6], indices=list(range(6)),
                max_ticks_per_source=900, max_cpu_seconds=120,
                max_wall_seconds=1800, camera_rate_hz=30,
                crop_xyxy=[40, 25, 344, 165],
                scope='First six fixed original CARRY practice tapes, at most900 controls each. Actual physical replay of all issued commands; no new opponent draws or outcome selection. All six attempted unless resource bound. This is observation acquisition, not six newly won games. Plain original ball, stock arm, fixed exterior stereo. Learning fields are RGB/time/own encoders and separately acquired exact-replay public ball centers only. No partner state, goal, action tape, native impact labels, seed, release or reward enters fitted features.',
                analysis='Identify ball kinks from public positions, then fit far disk normals/velocities from earlier/current RGB. Compare own-only, far-only, pooled geometric reflection law on own contacts from disjoint TT75 releases. No borrowed far actuator or stroke labels. A fit must improve own held outgoing velocity versus own-only and specular baseline by >=15%, with no worse90th percentile, before any native action proposal. If fewer than12 usable far contacts from >=3 releases, or far geometry is unsupported, stop without motor integration.',
                limitations='Far and own paddles have different physical mounting. A transferable local material response is a hypothesis, not assumed. Post-impact own attainment may evaluate a collision law but cannot itself be a deployable early motor feature; future candidate geometry must be predicted by the ordinary body model.')
    if PLAN.exists() and _read(PLAN) != spec:
        raise ValueError('Frozen TT231 acquisition changed')
    _write(PLAN, spec)
    print('sealed', _hash(PLAN), flush=True)


def acquire():
    # Imports and compilation happen before the measured experiment clock.
    from . import tt38_joint_mpc as mpc
    from .tt54_training_speedups import enabled
    from .tt19_view_full_game import digest_json
    plan = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in plan['sources'].items()):
        raise ValueError('Changed TT231 source')
    if RECEIPT.exists():
        raise ValueError('Do not overwrite a paid acquisition')
    source = _read(SOURCE)
    with np.load(BALLS) as z:
        cached_groups = z['groups'].copy()
        cached_sensor = z['sensor'].copy()
    wall, cpu = monotonic(), process_time()
    out = dict(schema='tt231_other_visual_contact_v1', protocol_sha256=_hash(PLAN),
               rows=[], complete=False, actual_controls=0, actual_stereo_pairs=0)
    x0, y0, x1, y1 = plan['crop_xyxy']

    def save():
        out.update(cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-wall)
        _write(RECEIPT, out)

    with enabled(), mpc.centered(source['ready']):
        for i, card in zip(plan['indices'], plan['cards'], strict=True):
            if (process_time()-cpu >= plan['max_cpu_seconds'] or
                    monotonic()-wall >= plan['max_wall_seconds']):
                break
            arena = mpc.arena()
            wide, rig, *_ = mpc.resources(arena)
            row = source['rows'][i]
            ticks, images, encoders, issued = [], [], [], []
            completed = False
            start = process_time()
            try:
                arena.launch(row['shot'], card=card)
                arena.partner.reset(seed=card['seed'])
                for tick, command in enumerate(row['actions'][:plan['max_ticks_per_source']]):
                    if (process_time()-cpu >= plan['max_cpu_seconds'] or
                            monotonic()-wall >= plan['max_wall_seconds']):
                        break
                    if tick % 2 == 0:
                        rgb = wide.capture()
                        images.append(np.stack([rgb[n][y0:y1, x0:x1].copy()
                                                for n in ('left', 'right')]))
                        ticks.append(tick)
                        encoders.append(arena.joints.copy())
                        out['actual_stereo_pairs'] += 1
                    _, _, done, capped, _ = arena.exchange(command, mpc.FAR_COMMAND)
                    issued.append(command)
                    out['actual_controls'] += 1
                    if done or capped:
                        completed = True
                        break
                until = float(arena.data.time)
                expected = [e for e in row['events'] if e['time'] <= until+1.e-8]
                exact_events = digest_json(arena.events) == digest_json(expected)
                exact_actions = np.array_equal(np.asarray(issued),
                                               np.asarray(row['actions'][:len(issued)]))
                mask = ((cached_groups[:, 0] == card['id']) &
                        (cached_groups[:, 1] == i) & (cached_sensor[:, 0] < until+1.e-8))
                learning = ROOT / f'public-{i:02d}.npz'
                if not (exact_events and exact_actions):
                    out['error'] = 'Actual replay differs; cached ball centers cannot be joined'
                else:
                    np.savez_compressed(learning, tick=np.asarray(ticks), rgb=np.asarray(images),
                                        encoders=np.asarray(encoders), sensor=cached_sensor[mask])
                out['rows'].append(dict(index=i, release=card['id'],
                    completed_source_point=completed, actual_controls=len(issued),
                    actual_stereo_pairs=len(images), exact_actions=exact_actions,
                    exact_event_prefix=exact_events, parity_until_s=until,
                    public_learning_file=str(learning) if exact_events and exact_actions else None,
                    learning_sha256=_hash(learning) if exact_events and exact_actions else None,
                    cached_public_ball_samples=int(mask.sum()),
                    cpu_seconds=process_time()-start,
                    audit_events=arena.events))
                save()
                print('acquired', i, card['id'], len(issued), 'exact', exact_events,
                      'cpu', round(out['cpu_seconds'], 3), flush=True)
                if not (exact_events and exact_actions):
                    raise ValueError(out['error'])
            except BaseException as error:
                out['exception'] = repr(error)
                save()
                raise
            finally:
                wide.close()
                arena.close()
    out['complete'] = True
    out['status'] = ('completed_fixed_acquisition' if len(out['rows']) == 6
                     else 'bounded_partial_acquisition')
    save()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'acquire'))
    args = parser.parse_args()
    freeze() if args.mode == 'plan' else acquire()
