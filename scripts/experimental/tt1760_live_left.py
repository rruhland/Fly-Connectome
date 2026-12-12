"""Play the two fast left-wing searches against the unchanged live near learner."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

from . import tt1703_live_elbow as live
from . import tt1720_fast_left as pressure
from . import tt1721_depth_priority as depth
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1760_live_left')
BASES = {'1703': live.ROOT, '1507': Path('artifacts/tt1507_new_target/target')}
L, W = live.L, live.W
spin = pressure.pilot.spin
base_choose = spin.choose


def choose(p, target, position, velocity, now, short_ball):
    args = p, target, position, velocity, now, short_ball
    req = p.requests[-1]
    if target[0] > -.40 or not req['leg']:
        return base_choose(*args)
    guide_attempts, depth_attempts = [], []
    guide = pressure.staged(base_choose, req['leg'], guide_attempts)
    stroke, note = guide(*args)
    mode = 'guide' if 'pressure_forecast' in note else None
    if mode is None and guide_attempts:
        strong = depth.prioritized(pressure.staged, base_choose, req['leg'], depth_attempts)
        with patch.object(pressure, 'OFFSETS', depth.OFFSETS):
            extra, trial = strong(*args)
        if extra is not None and 'pressure_forecast' in trial:
            stroke, note, mode = extra, trial, 'depth'
    req.setdefault('left_search', []).append(dict(time_s=now, guide=guide_attempts, depth=depth_attempts, selected=mode))
    if mode:
        note = dict(note, fast_left_mode=mode)
    return stroke, note


def design(panel):
    source = BASES[panel]
    output = ROOT / panel
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / 'protocol.json'
    original = source / 'protocol.json'
    p = _read(original)
    manifest = _read(source / 'prior.json')
    if manifest['protocol'] != _hash(original):
        raise ValueError('Changed comparator source')
    files = [Path(m.__file__) for m in (live, L, W, pressure, depth, spin)]
    files += [Path(__file__), original, source / 'prior.json', source / 'replay/prior.json',
              pressure.ROOT / 'summary.json', depth.ROOT / 'summary.json']
    for i, digest in zip(p['indices'], manifest['files'], strict=True):
        tape = source / f'prior-{i:02}.json.gz'
        if _hash(tape) != digest:
            raise ValueError('Changed original game')
        files.append(tape)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    p.update(roles=['prior'], linked_panel=panel,
             method='Use the entire archived TT1703 or TT1507 roster, original initial TT994 '
             'memory, public optical controller and independent ordinary online updates. '
             'For earned x<=-.40 requests, try TT1720 and then TT1721 with the original '
             'nominal draw, hardware, qualifying flight checks and incumbent fallback. '
             'Measure actual replies, variation, signed coverage, arm outcomes and '
             'first matched differences. Reissue every signed control independently. '
             'The TT1703 panel was outside the earlier pilot. TT1507 includes the '
             'TT1720 and TT1721 development successes and is a separate historical check.',
             gate='At least one additional physically certified signed left opportunity with '
             'both large-change flags and at least 99 percent replies. Keep all complete '
             'streaks, symmetric wing counts, variation and changes in arm outcomes.')
    if protocol.exists() and _read(protocol) != p:
        raise ValueError('Existing live plan changed')
    _write(protocol, p)
    verify_plan(panel)


def verify_plan(panel):
    protocol = ROOT / panel / 'protocol.json'
    p = _read(protocol)
    if any(_hash(Path(f)) != h for f, h in p['pins'].items()):
        raise ValueError('Live study source changed')
    original = _read(BASES[panel] / 'protocol.json')
    if any(p[k] != original[k] for k in ('deck', 'start', 'indices')):
        raise ValueError('Shared start, deck or memory changed')
    return protocol


@contextmanager
def study(panel):
    protocol = verify_plan(panel)
    folder = protocol.parent
    info = SimpleNamespace(ROOT=folder, PLAN=protocol)
    bank = BASES[panel] / 'policy.npz' if panel == '1507' else L.BANK
    with (patch.multiple(L, ROOT=folder, PLAN=protocol, BANK=bank, N=len(_read(protocol)['indices'])),
          patch.multiple(W, ROOT=folder / 'replay', ROLES={'prior': info}),
          patch.object(spin, 'choose', choose)):
        yield


def run(panel, slot):
    with study(panel):
        L.run('prior', slot)


def witness(panel):
    with study(panel):
        W.witness('prior')


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
