"""Reissue only recorded changed whole points in an independent exact CAD witness."""

from . import tt221_local_boundary as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt54_training_speedups import enabled

OUT = t.ROOT / 'changed-replay.json'


def compare(a, b):
    first = t.obs.first_delta(a['actions'], b['actions'])
    if first is None:
        return None
    time = first * t.MP.DT
    ea, eb = [[e for e in u['events'] if e['time'] <= time] for u in (a, b)]
    assert ea == eb
    matches = []
    pairs = zip(a['placements']['delivered'], b['placements']['delivered'])
    for j, (v, w) in enumerate(pairs):
        same = all(v[k] == w[k] for k in ('far_contact', 'near_bounce'))
        matches.append(dict(leg=j, same_real_incoming=same, paid=[v['near_landed'], w['near_landed']]))
    return dict(first_different_command=first, event_prefix_exact=True,
                same_incoming_and_outcome=matches)


def run():
    t.checked()
    files = {'practice': t.DATA, 'held': t.HELD}
    p = {k: _read(f) for k, f in files.items()}
    if not all(x['complete'] for x in p.values()):
        raise ValueError('Wait for both full practice and assessment before independent replay')
    manifest = {}
    with enabled(cameras=False), t.MP.centered(_read(t.fb.SOURCE)['ready']):
        native = t.MP.arena(width=64, height=48)
        cad = t.MP.arena(width=64, height=48, detail='cad')
        check = CourtClearance(cad.model, articulated=True)
        try:
            for mode, pack in p.items():
                selected = []
                for r in pack['rows']:
                    signed = r['arms']['signed']
                    comparisons = {name: compare(x, signed) for name, x in r['arms'].items() if name != 'signed'}
                    if not any(comparisons.values()):
                        continue
                    c = r['card']
                    arms = {}
                    for tag, game in r['arms'].items():
                        native.launch(game['shot'], card=c)
                        native.partner.reset(seed=c['seed'])
                        guarded(native, check)
                        contacts = []
                        with contact_observer(native, contacts):
                            for command in game['actions']:
                                native.exchange(command, t.MP.FAR_COMMAND)
                        if (digest_json(native.events) != digest_json(game['events']) or
                                digest_json(native.point_placements()) != digest_json(game['placements'])):
                            raise ValueError('Physical score, event or opponent tape changed')
                        verify_clearance(native)
                        arms[tag] = dict(clearance=native.clearance_result(),
                                         scored_own=game['score']['learner'], near_contacts=contacts,
                                         event_hash=digest_json(native.events))
                    selected.append(dict(release=c['id'], comparisons=comparisons, arms=arms))
                    print(mode, c['id'], {k: (r['scored_own'], r['clearance']['penetration_samples'])
                                         for k, r in arms.items()}, flush=True)
                manifest[mode] = selected
        finally:
            cad.close()
            native.close()
    _write(OUT, dict(inputs={k: _hash(f) for k, f in files.items()}, native=manifest))


if __name__ == '__main__':
    run()
