"""Trace all actual native offers from a sealed active TT263 tape, without the learner."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from time import process_time

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt31_ready import centered
from . import tt263_reactive_commission as test
from . import tt263_reactive_opponent as opponent


def realized_pay(rows):
    """Keep paid labels distinct from a path observed at the chosen patch."""
    table = defaultdict(Counter)
    for r in rows:
        p = {row['leg']: row for row in r['placements']['delivered']}
        for reply in r['replies']:
            if reply['legal_delivery']:
                offer = p[reply['leg']]
                label = reply['actual_sector']
                table[label]['offers'] += 1
                table[label]['touched'] += offer['near_contact'] is not None
                table[label]['paid'] += offer['near_landed']
                table[label]['first_choice'] += reply['rank']==0
    return {k:dict(v) for k,v in table.items()}


def run(source, output):
    d = _read(source)
    if len(d['cards']) != len(d['rows']):
        raise ValueError('Wait for the complete blinded active panel; no partial points')
    source_hash = _hash(source)
    t = process_time()
    rows = []
    with centered(d['ready']), closing(opponent.arena()) as a:
        for card, old in zip(d['cards'],d['rows'],strict=True):
            actual = test.capture(a,card,old['shot'],tape=old['actions'])
            prior = [old[k] for k in ('events','placements','score')]
            replay = [actual[k] for k in ('events','placements','score')]
            if digest_json(prior) != digest_json(replay):
                raise ValueError(f'Native issued-action or referee replay diverged on {card["id"]}')
            actual['paid_by_selected_sector'] = [dict(leg=o['leg'],sector=o['selected_sector'],paid=o['near_landed'])
                                                 for o in actual['placements']['delivered']]
            rows.append(actual)
            print(card['id'],len(actual['replies']),actual['score']['learner'],len(actual['actions']),flush=True)
    if _hash(source)!=source_hash:
        raise ValueError('Active source changed during blind replay')
    output.parent.mkdir(parents=True,exist_ok=True)
    _write(output,dict(source=str(source),source_sha256=source_hash, profile=opponent.PROFILE,
                       opponent_sha256=_hash(Path(opponent.__file__)), rows=rows,summary=test.summarize(rows),
                       pay_by_actual_proof=realized_pay(rows),
                       cpu_s=process_time()-t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    v=p.parse_args()
    run(v.source,v.output)
