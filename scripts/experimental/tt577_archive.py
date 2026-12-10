"""Read recorded public joint feedback and actual motor issuance, never reissue a tape."""
from collections import Counter
from pathlib import Path
from math import ceil

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ART = Path('artifacts')
ROOT = ART / 'tt577_direct_atlas'
MANIFEST = ROOT / 'archive-census.json'
SOURCES = ('mentor', 'ordinary', 'rollin', 'assisted')


def paths():
    tt555 = ART / 'tt555_predictive_state/fit-protocol.json'
    tt480 = ART / 'tt480_transition_actor/native.protocol.json'
    return dict(mentor=sorted((ART / 'tt476_teacher_capacity/teacher').glob('*.json.gz')),
                ordinary=[Path(f) for f in _read(tt555)['sources']],
                rollin=sorted((ART / 'tt488_shadow_dagger').glob('train-??.json.gz')),
                assisted=sorted((ART / 'tt480_transition_actor/practice').glob('*.json.gz')),
                registries=[tt555, tt480])


def full_records():
    listed = paths()
    real_shots = _read(listed['registries'][1])['shots']
    for family in SOURCES:
        for f in listed[family]:
            tape = _read(f)
            if family == 'ordinary':
                group = tape['points'][0]['card']['id']
                for p in tape['points']:
                    yield family, f, group, p['card']['id'], p['shot'], p, p['record']['public_demonstration']
            elif family == 'rollin':
                raw = tape['card']['id']
                if any(p['expert_actuated'] for p in tape['public']):
                    raise ValueError('TT488 data must be actual unassisted student roll-ins')
                yield family, f, raw, raw, tape['shot'], tape, tape['public']
            else:
                raw = tape['id']
                record = tape['record']
                shot = record['shot'] if family == 'mentor' else real_shots[str(raw)]
                yield family, f, raw, raw, shot, record, record['public_demonstration']


def launch(shot):
    return digest_json({k: v for k, v in shot.items() if k != 'id'})


def unique_records():
    ids, flights = set(), set()
    for fam, path, group, rid, shot, rec, public in full_records():
        key = launch(shot)
        if rid in ids or key in flights:
            continue
        ids.add(rid)
        flights.add(key)
        if len(rec['actions']) != len(public) or any(
            z['t'] != i or z['u'] != u
            for i, (u, z) in enumerate(zip(rec['actions'], public, strict=True))
        ):
            raise ValueError(f'Unsigned or misaligned source {path}/{rid}')
        yield fam, path, group, rid, shot, rec, public


def late_indices(leg):
    h, f = leg['near_contact'], leg['far_contact']
    if h is None or f is None:
        return range(0)
    start = ceil(f['time'] * 60 - 1.e-7)
    end = ceil(h['time'] * 60 - 1.e-7) - 1
    return range(max(0, start, end - 21), end + 1)


def visible(z):
    return z['x'] is not None and z['x'][4] < -.9 and z.get('q') is not None and z.get('ref') is not None


def advantage(before, after):
    if before is None or after is None:
        return None
    delta = float(after['legal']) - float(before['legal'])
    if delta or not before['legal']:
        return delta
    if all(r['powered'] and r['next_legal'] is not None for r in (before, after)):
        return .4 * (float(after['next_legal']) - float(before['next_legal']))
    return 0.


def correction_records():
    """Actual signed targets only, with the factual pre-action stock control recorded on each clock."""
    for tag, directory in (
        ('tt553', 'tt553_relative_practice'), ('tt558', 'tt558_broader_practice'),
        ('tt559', 'tt559_learner_body')
    ):
        cases = {}
        for role in ('half', 'mentor'):
            for p in sorted((ART / directory).glob(f'??-*-{role}.json.gz')):
                z = _read(p)
                if not z['cut'] or not z.get('matched', z.get('same_original_incoming', False)):
                    continue
                gain = advantage(z['original'], z['graded'])
                if gain is None:
                    continue
                key = z['card']['id'], z['graded']['incoming']
                if not isinstance(key[1], str):
                    key = key[0], digest_json(key[1])
                rows = [o for o in z['public_issued'] if visible(o)]
                if any(actual['issued'] != z['actions'][actual['t']] for actual in rows):
                    raise ValueError(f'Unissued coach target {p}')
                if not rows:
                    continue
                energy = sum(sum((u - b)**2 for u, b in zip(a['issued'][:5], a['base'][:5])) for a in rows)/len(rows)
                old = cases.get(key)
                if old is None or (gain, -energy) > (old[3], -old[4]):
                    cases[key] = tag, p, z, gain, energy, rows
        yield from cases.values()


def census():
    ROOT.mkdir(exist_ok=True)
    totals = {k: Counter() for k in SOURCES}
    clusters = {k: set() for k in SOURCES}
    paid_groups = {k: set() for k in SOURCES}
    records = []
    for tag, f, group, rid, shot, row, public in unique_records():
        placed = row['placements']['delivered']
        clocks = sum(sum(visible(public[i]) for i in late_indices(w)) for w in placed if w['near_landed'])
        paid = sum(bool(w['near_landed']) for w in placed)
        covered = sum(any(visible(public[i]) for i in late_indices(w)) for w in placed if w['near_landed'])
        data = dict(clocks=len(public), observed=sum(x['x'] is not None for x in public),
                    receipts=len(placed), paid=paid, late_visible_samples=clocks, covered_paid=covered)
        records.append(dict(family=tag, source=str(f), group=group, id=rid, flight=launch(shot), **data))
        totals[tag].update(data)
        clusters[tag].add(group)
        if paid:
            paid_groups[tag].add(group)
    positive = []
    for tag, f, z, gain, power, rows in correction_records():
        original, actual = z['original'], z['graded']
        material = sum(max(abs(u - b) for u, b in zip(a['issued'][:5], a['base'][:5])) >= .025 for a in rows)
        positive.append(dict(family=tag, source=str(f), id=z['card']['id'], flight=launch(z['shot']),
                             ordinal=z['cut'].get('leg', z.get('leg')), cut_clock=z['cut']['t'],
                             paid=actual['legal'], paired_gain=gain, rescued=not original['legal'] and actual['legal'],
                             visible_samples=len(rows), material_samples=material))
    source_files = {*paths()['registries'], *[Path(r['source']) for r in records],
                    *[Path(r['source']) for r in positive]}
    summary = {k: dict(**totals[k], original_start_groups=len(clusters[k]), groups_with_payment=len(paid_groups[k]),
                       measured_point_releases=sum(r['family'] == k for r in records)) for k in SOURCES}
    banks = {}
    for k in ('tt553', 'tt558', 'tt559'):
        q = [v for v in positive if v['family'] == k and v['paired_gain'] > 0 and v['material_samples']]
        banks[k] = dict(useful_corrections=len(q), paid_rescues=sum(z['rescued'] for z in q),
                        visible_samples=sum(z['visible_samples'] for z in q),
                        material_samples=sum(z['material_samples'] for z in q))
    _write(MANIFEST, dict(sources=summary, actions_are_actual=True, rows=records, corrections=banks,
                          matched_rows=positive, pins={str(f): _hash(f) for f in sorted(source_files)},
                          scope='Conservative selected archive census, not all legacy project data. One dense '
                                'sequence per unique measured release and launch fingerprint. Carry remains in '
                                'the starting release group. Camera/encoder/ref inputs aligned to exact signed '
                                'joint output. A receipt must actually pay to count as a paid sequence. '
                                'The up-to-22-control inbound window uses saved possession and actual contact '
                                'for retrospective analytic eligibility only, never as a runtime feature. '
                                'Matched actual better actions have a separate ledger and are not added as '
                                'independent launches to the dense demonstration counts.'))
    print('TT577 aligned archive', summary, banks, flush=True)


if __name__ == '__main__':
    census()
