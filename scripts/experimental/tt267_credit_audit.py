"""Audit the actual paid-hit side of each retained new stock motor fragment."""

from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import tt267_wing_curriculum as trial, tt37_joint_report as witness
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def count_paid_fragments(doc, origin_serial, attained_serial, tag_strings):
    if attained_serial != origin_serial + len(doc['rows']):
        raise ValueError('Stock application did not preserve the actual practice chronology')
    hit_index = {}
    paid_per_sector = Counter()
    for i,(card,row) in enumerate(zip(doc['cards'][:len(doc['rows'])],doc['rows'],strict=True)):
        earned = [o for o in row['placements']['delivered'] if o['near_landed']]
        if len(earned) != row['score']['learner']:
            raise ValueError('Paid return not linked to real native delivery')
        for score,hit in enumerate(earned,1):
            sector = hit['selected_sector']
            tag = ('live', origin_serial + i + 1, score)
            hit_index[tag] = (sector, card['id'], hit['leg'])
            paid_per_sector[sector] += 1
    by_sector, retained, old = Counter(), Counter(), 0
    for tag in map(literal_eval, tag_strings):
        if tag[0] != 'live' or tag[1] <= origin_serial:
            old += 1
            continue
        if tag not in hit_index:
            raise ValueError('Newly retained motor tag has no paid native outcome')
        side, _, _ = hit_index[tag]
        by_sector[side] += 1
        retained[tag] += 1
    return dict(earned_by_selected_sector=dict(paid_per_sector), rows_by_selected_sector=dict(by_sector),
                old_rows=old, rows_total=len(tag_strings),
                fragments=[dict(serial=t[1], score=t[2], retained_fragments=count,
                                sector=hit_index[t][0], release=hit_index[t][1], leg=hit_index[t][2])
                           for t,count in sorted(retained.items())])


def run():
    p = trial.checked()
    full = _read(trial.PRACTICE)
    if full['cards'] != p['practice'] or len(full['rows']) != len(full['cards']):
        raise ValueError('No completed learning-dose claim before all scheduled rows')
    start, exit_ = [trial.trial.inner.stock.weights(v) for v in (trial.START,trial.PRACTICE)]
    with np.load(start,allow_pickle=False) as a, np.load(exit_,allow_pickle=False) as b:
        tags = count_paid_fragments(full,int(a['serial']),int(b['serial']),b['tags'])
    d = dict(tags=tags, practice_sha256=_hash(trial.PRACTICE), bank_sha256=_hash(exit_))
    _write(trial.ROOT/'earned.json',d)
    print('earned', tags['earned_by_selected_sector'], tags['rows_by_selected_sector'], flush=True)


def verify():
    """Replay only an actual matched wing conversion, if the prospective gate passed."""
    out = _read(trial.ROOT/'results.json')
    if not out.get('paired',{}).get('passed'):
        print('No claimed new matched wing gain to replay',flush=True)
        return
    row = next(v for v in out['paired']['games'] if any(m['sector'] in ('left','right') and
               m['pay']=='0_to_1' for m in v['matches']))
    audit = []
    for role in ('entry','carried'):
        path = trial.output(role)
        doc = _read(path)
        i = next(k for k,c in enumerate(doc['cards']) if c['id'] == row['id'])
        c, actual = doc['cards'][i], doc['rows'][i]
        with patch.object(witness,'arena',trial.opponent.arena):
            res = witness.replay_case(doc['ready'],'random',c,actual)
        if res['event_sha256'] != digest_json(actual['events']) or res['launches'] != 1:
            raise ValueError('Independent real replay diverged')
        audit.append(dict(role=role,tape_sha256=_hash(path),**res))
    _write(trial.ROOT/'native-witness.json',dict(source=row,audit=audit))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('earned','verify'))
    (run if parser.parse_args().stage == 'earned' else verify)()
