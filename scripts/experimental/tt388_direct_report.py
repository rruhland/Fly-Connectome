"""Compare search-free physical play with the planner on the same first arrivals."""
from . import tt388_direct_transfer as study
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write


def describe(path):
    tape = _read(path)
    summary = _read(path.with_suffix('').with_suffix('.summary.json')) if (
        path.with_suffix('').with_suffix('.summary.json').exists()) else None
    counts = summary['all'] if summary else {}
    return dict(tape_sha256=_hash(path),
                returns=[r['score']['learner'] for r in tape['rows']],
                offers=[r['score']['opponent'] for r in tape['rows']],
                controls=sum(len(r['actions']) for r in tape['rows']),
                near_searches=sum(len(r['searches']) for r in tape['rows']),
                untouched=counts.get('untouched'), touch_faults=counts.get('touch_fault'))


def compare(teacher_path, pupil_path):
    teacher, pupil = _read(teacher_path), _read(pupil_path)
    if teacher['cards'] != pupil['cards'] or len(pupil['rows']) != len(teacher['cards']):
        raise ValueError('Need both complete, identically assigned full-game sets')
    openings = []
    for card, original, direct in zip(pupil['cards'], teacher['rows'], pupil['rows'], strict=True):
        a, b = (r['placements']['delivered'] for r in (original, direct))
        row = dict(id=card['id'], teacher_delivered=bool(a), pupil_delivered=bool(b))
        if a and b:
            row['identical_incoming'] = arrival(original['events'], a[0]) == arrival(direct['events'], b[0])
            for key, offer in [('teacher', a[0]), ('pupil', b[0])]:
                contact = offer['near_contact']
                row[key] = dict(touched=contact is not None, legal=offer['near_landed'],
                                contact_xyz=contact['ball'] if contact else None)
        openings.append(row)
    return dict(teacher=describe(teacher_path), pupil=describe(pupil_path), openings=openings)


def report():
    results = {}
    for cohort, teacher in [('tt381', study.law.ROOT / 'mixed.json.gz'),
                            ('held', study.ROOT / 'held-baseline-mixed.json.gz')]:
        results[cohort] = compare(teacher, study.ROOT / f'{cohort}-raw-mixed.json.gz')
    _write(study.ROOT / 'comparison.json', results)
    return results


if __name__ == '__main__':
    report()
