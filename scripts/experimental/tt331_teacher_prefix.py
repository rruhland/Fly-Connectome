"""Check if the known tracking rescue survives handing back at first stock search."""
from pathlib import Path
from unittest.mock import patch

from . import tt328_continuous_feedback as replay
from . import tt329_partial_runtime as speed
from . import tt330_ordinary_tracking as ordinary
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt331_direct_preparation')/'teacher-prefix'
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'result.json'
ID,CAP=4083,3


class FastTracking(ordinary.simple.Tracking):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.flight=speed.attach(self.flight)


class SearchCutoff(replay.EpisodeParticipant):
    def __init__(self,*a):
        super().__init__(*a,controller=FastTracking)

    def action(self,t,eye,x,q,ref,current,notes):
        if notes[self.offset:] and self.active.end is None:
            self.active.end=dict(tick=t,reason='stock_search_handoff')
            return current
        return super().action(t,eye,x,q,ref,current,notes)


def known(file,c):
    d=_read(file)
    j=d['cards'].index(c)
    return d['rows'][j]


def opening(row):
    f=row['placements']['delivered']
    return (arrival(row['events'],f[0]) if f else None,
            bool(f and f[0]['near_landed']),bool(len(f)>1 and f[0]['near_landed']))


def run():
    p=replay.checked()
    c=next(c for c in p['assessment'] if c['id']==ID)
    old=replay.ROOT/'stock.json.gz'
    taught=ordinary.ROOT/'feedback.json.gz'
    s,b=[known(f,c) for f in (old,taught)]
    if opening(s)!=(opening(b)[0],False,False) or opening(b)[1:]!=(True,True) or b['score']['learner']!=10:
        raise ValueError('Expected the original exact 4083 0→10 ordinary exercise')
    pins=(replay.PLAN,ordinary.PLAN,old,taught,Path(ordinary.simple.__file__),
          Path(speed.__file__),Path(replay.__file__),replay.SOURCE,replay.STOCK.weights(replay.SOURCE))
    setup=dict(assessment=[c],shots={str(ID):p['shots'][str(ID)]},cap=CAP,
               inputs={str(f):_hash(f) for f in pins},
               scope='Postselected known full-teacher success, not an acquisition nor an assessment. '
                     'Repeat its exact early controls, then hand back irreversibly at the first actual current-receive stock search. '
                     'Use the original ordinary point and keep failures; stop only after first actual powered answer or natural end.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if not PLAN.exists():
        _write(PLAN,setup)
    elif _read(PLAN)!=setup:
        raise ValueError('Do not replace the original physical prefix experiment')
    with patch.object(replay,'CAP',CAP),patch.object(replay.STOCK,'CAP',CAP):
        doc=replay.run('feedback',plan=PLAN,folder=ROOT,participant=SearchCutoff)
    a=doc['rows'][0]
    first=a['searches'][0]['tick']
    ev=lambda r:[e for e in r['events'] if e['time']<=first/60.+1.e-9]
    if (opening(a)[0]!=opening(b)[0] or a['actions'][:first]!=b['actions'][:first]
        or digest_json(ev(a))!=digest_json(ev(b)) or first!=b['searches'][0]['tick']):
        raise ValueError('Early-only teacher did not match the exact effective teacher prefix')
    x=a['tt328']['episodes'][0]
    if x['end']!=dict(tick=first,reason='stock_search_handoff') or any(r['tick']>=first for r in x['changed']):
        raise ValueError('Teacher did not relinquish authority at the public nominal search')
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),early_prefix_ticks=first,
                       opening_sha256=opening(a)[0],before_after_own_far={
                           k:[r['score'][x] for x in ('learner','opponent')] for k,r in
                           (('stock',s),('unchanged_full_teacher',b),('early_only_short',a))},
                       paid_and_answered={k:opening(r)[1:] for k,r in
                           (('stock',s),('unchanged_full_teacher',b),('early_only_short',a))},
                       first_taught_command=x['changed'][0]['tick'],
                       identical_effective_teacher_through_first_search_prefix=True,
                       first_full_teacher_commands_after_handoff=[q['tick'] for q in b['tt328']['episodes'][0]['changed'] if q['tick']>=first],
                       tape_sha256=_hash(ROOT/'feedback.json.gz')))


if __name__=='__main__':
    run()
