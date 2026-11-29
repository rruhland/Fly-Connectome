"""Independently replay original-body TT175 command tapes and summarize its registered gate."""

from argparse import ArgumentParser

from . import tt175_protected_chunks as t
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt54_training_speedups import enabled


def report():
    source = _read(t.RESULT)
    rows=[]
    for r in source['rows']:
        row={'id':r['case']['id'],'leg':r['case']['leg'],'routine':r['case']['history_paid']}
        for tag in t.ARMS:
            summary=r['summary'][tag].copy(); first=summary['first_changed_command']
            summary['issued_composed_or_retrieved']=bool(first is not None and any(
                n['selected'] and n.get('robust',0) and n['tick']<=first
                for n in r['arms'][tag]['chunks']))
            row[tag]=summary
        rows.append(row)
    def arm_counts(tag):
        return dict(changed=sum(r[tag]['first_changed_command'] is not None for r in rows),
                    emitted=sum(r[tag]['emitted'] for r in rows), selected=sum(r[tag]['selected'] for r in rows),
                    learned_hard=sum(r[tag]['paid'] and not r['stock']['paid'] for r in rows),
                    answered_hard=sum(r[tag]['paid'] and r[tag]['next_answer'] and not r['stock']['paid'] for r in rows),
                    direct_hard=sum(r[tag]['paid'] and not r['stock']['paid'] and r[tag]['issued_composed_or_retrieved'] for r in rows),
                    direct_answered=sum(r[tag]['paid'] and r[tag]['next_answer'] and not r['stock']['paid'] and r[tag]['issued_composed_or_retrieved'] for r in rows),
                    routine_paid=sum(r[tag]['paid'] and r['routine'] for r in rows),
                    lost_stock=sum(r['stock']['paid'] and not r[tag]['paid'] for r in rows))
    score={a:arm_counts(a) for a in t.ARMS}
    gate=bool(source['complete'] and not score['blind']['lost_stock'] and
              (score['blind']['direct_answered'] or score['blind']['direct_hard']>=2))
    out=dict(protocol=_hash(t.PLAN),tape=_hash(t.RESULT),complete=source['complete'],
             advance_to_whole_games=gate,counts=score,rows=rows)
    _write(t.ROOT/'physical-summary.json',out)
    print('TT175 matched physical',score,'whole game gate',gate,flush=True)


def replay():
    source=_read(t.RESULT); old=_read(t.acquisition.SOURCE); rows=[]
    with enabled(cameras=False),t.MP.centered(old['ready']):
        arena=t.MP.arena(width=64,height=48)
        cad=t.MP.arena(width=64,height=48,detail='cad')
        clearance=CourtClearance(cad.model,articulated=True)
        try:
            for r in source['rows']:
                card=r['card']
                for tag in ('stock','blind','nearest'):
                    row=r['arms'][tag]
                    # Identical native command tapes have exactly one physical replay.
                    if tag!='stock' and row['actions']==r['arms']['stock']['actions']:
                        if any(row[k]!=r['arms']['stock'][k] for k in ('events','placements','score')):
                            raise ValueError('Identical physical command tape claims different outcomes')
                        continue
                    arena.launch(row['shot'],card=card); arena.partner.reset(seed=card['seed']); guarded(arena,clearance)
                    native_contacts=[]
                    with contact_observer(arena,native_contacts):
                        for u in row['actions']:arena.exchange(u,t.MP.FAR_COMMAND)
                    expected=[digest_json(row[z]) for z in ('events','placements','score')]
                    if [digest_json(z) for z in (arena.events,arena.point_placements(),audit(arena.events,opening_side=1))]!=expected:
                        raise ValueError('Real command tape did not independently replay')
                    verify_clearance(arena)
                    rows.append(dict(id=card['id'],arm=tag,events_placements_score_digest=expected,
                                     CAD=arena.clearance_result(),solver_contacts=native_contacts))
                    print('TT175 independent',card['id'],tag,arena.clearance_result(),flush=True)
        finally:
            arena.close();cad.close()
    _write(t.ROOT/'independent-replay.json',dict(source=_hash(t.RESULT),protocol=_hash(t.PLAN),original_body=True,rows=rows))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--replay',action='store_true')
    replay() if parser.parse_args().replay else report()
