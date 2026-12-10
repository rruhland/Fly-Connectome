"""Verify immutable TT558 sources across a reservation-identical TT557 revision."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt558_practice_roster as G
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ORIGIN=Path('artifacts/tt557_online_course/protocol.json')
REGISTERED=ORIGIN.parent/'prototype-contact-label/protocol.json'
OUT=G.ROOT/'reservation-provenance.json'
KEYS=('assessment','shots','continuation_ids','continuation_decks','retention','fingerprints','noise_seeds')


def verify():
    p=_read(G.PLAN)
    checked=Path(ORIGIN)
    changed=[]
    for name,expected in p['pins'].items():
        f=Path(name)
        if _hash(f)==expected:continue
        if f!=checked or _hash(REGISTERED)!=expected:
            raise ValueError(f'Unregistered practice source change {name}')
        old,new=map(_read,(REGISTERED,checked))
        same={k:digest_json(old[k])==digest_json(new[k]) for k in KEYS}
        old_used=set(G.reserved(old));new_used=set(G.reserved(new))
        own={int(q['id']) for q in p['assignments']}
        _,raw=G.R.S.match.measured()
        pool,_=G.R.S.match.measured()
        opponent_density={digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
                          for i in new_used if i in raw}
        if (not all(same.values()) or own.intersection(new_used) or
             {r['release_fingerprint'] for r in p['assignments']}.intersection(opponent_density)):
            raise ValueError('TT557 reservation changed or intersects TT558 practice')
        changed.append(dict(current=str(checked),current_sha256=_hash(checked),
                registered_archive=str(REGISTERED),registered_sha256=expected,identical_fields=same,
                protected_ids_old=len(old_used),protected_ids_current=len(new_used),
                no_release_or_fingerprint_overlap=True))
    d=dict(original_tt558_protocol_sha256=_hash(G.PLAN),practice_assignment_count=len(p['assignments']),
           changed_reservation_only=changed,
           scope='TT557 independently changed its prototype learning credit and sampling recipe before its full course. '
                 'Its exact originally pinned file is retained. Enrollment, reserves and retention physically match. '
                 'No TT558 protocol, source state, intervention, recorded branch or release assignment changed.')
    if OUT.exists() and _read(OUT)!=d:
        raise ValueError('Tracked reservation provenance changed again')
    if not OUT.exists():_write(OUT,d)
    return p


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('check','resume'));cli.add_argument('--core',type=int,default=1)
    args=cli.parse_args()
    if args.stage=='check':verify()
    else:
        from . import tt558_physical_collection as C
        with patch.object(G,'seal',verify):C.run(args.core)
