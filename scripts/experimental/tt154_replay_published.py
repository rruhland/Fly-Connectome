"""Reproduce the published TT154 physical solver trials from a compact tape pack."""
import argparse

from . import tt154_actuator_curriculum as m
from . import tt154_actuator_teacher as t
from .tt40_low_feasibility import replay_prefix
from .tt44_paired_credit import State

PACK = m.ROOT/'source-tapes.json.gz'


def run(group, index):
    docket = m._read(m.PLAN)
    pack = m._read(PACK)
    if pack['source_sha256'] != docket['source_sha256'] or pack['ready'] != docket['ready']:
        raise ValueError('Tape pack and exact source protocol disagree')
    source = {r['case']['release']:r for r in pack['rows']}
    expected = m._read(m.OUT if group=='mechanism' else t.OUT)
    lock = m.PLAN if group=='mechanism' else t.PLAN
    if expected['protocol_sha256'] != m._hash(lock) or not expected['complete']:
        raise ValueError('Incomplete or changed physical comparison')
    indices = range(len(expected['rows'])) if index is None else [index]
    with m.enabled(), m.mpc.centered(pack['ready']):
        a = m.mpc.arena(width=64,height=48,detail='cad')
        try:
            clear = m.GripClearance(a.model,stock=True)
            for i in indices:
                case = expected['rows'][i]
                s = source[case['case']['release']]
                if s['case'] != case['case']:
                    raise ValueError('Changed source card')
                original, card = s['source_row'], s['card']
                if group=='mechanism':
                    for k, f in (('stock',1.),('assist',m.FACTOR)):
                        actual = m.trial(a,clear,original,card,case['case'],f)
                        reported = case[k]
                        for item in ('incoming','event_sha256','actual_plane','score','near','answered','clearance'):
                            if actual[item] != reported[item]:
                                raise ValueError(f'Unreproduced {k} {item}')
                else:
                    a.sample_clearance(False)
                    if replay_prefix(a,original,card,case['cut']) != case['prefix']:
                        raise ValueError('Teacher prefix changed')
                    state = State(a)
                    target = original['placements']['delivered'][case['case']['leg']]
                    for arm in case['arms'].values():
                        for z in arm['played']:
                            p = dict(z['proposal'],rates=z['suffix'])
                            actual = t.physical(a,state,clear,case['case'],target,case['cut'],p,arm['factor'])
                            for item in ('events','placement','contact','score','answered','clearance','real_qualified'):
                                if m.digest_json(actual[item]) != m.digest_json(z[item]):
                                    raise ValueError(f'Unreproduced teacher {item}')
                print('verified', group, i, case['case']['release'], flush=True)
        finally:
            a.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=('mechanism','attainment'))
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    run(args.group,args.index)
