"""Frozen TT538 forecaster on every registered TT537 win-carry streak."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from . import tt537_dense_streaks as S, tt538_learned_half_frame as F
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt541_half_frame_streaks')
PLAN = ROOT / 'protocol.json'
SENTINEL = ROOT / 'stock-pass-through.json'
EXACT = ('card', 'shot', 'actions', 'events', 'placements', 'even', 'captures')
BASE = S.V.Interleaved


def seal():
    parent = S.seal()
    optic = F.seal()
    train = {r['id'] for r in optic['decks']['train']}
    assigned = [r['id'] for r in parent['assessment']]
    reserve = parent['continuation_ids']
    if len(assigned) != 24 or len(reserve) != 24 or len(set(assigned+reserve))!=48 or train.intersection(assigned+reserve):
        raise ValueError('Changed launch assignment or TT538 fitting overlap')
    paths = [S.PLAN,S.QUOTA,Path(S.__file__),Path(__file__),F.PLAN,F.MODEL,F.GRADE,Path(F.__file__)]
    d = dict(schema='tt541-frozen-same-roster-learned-half-frame',
             assessment=parent['assessment'],continuation_ids=reserve,shots=parent['shots'],
             exact_physical_fingerprints=parent['exact_physical_fingerprints'],
             pins={str(f): _hash(f) for f in paths}, stock_sentinel_index=0,
             assignment='All 24 TT537 independent assigned starts in original order and exactly the same prescribed reserve and seeds '
                        'on each legitimate win or let. No tuning or exclusions. Pin both training inputs and parent protocol before '
                        'reading any TT537 scored result. The original no-change TT537 stock role is the comparator.',
             treatment='Insert fixed TT538 Transition after original 30 Hz public optical observation. Even inputs and original optical '
                       'history exact; missing stock observations stay missing. Never render an odd image. Same stock direct controller, '
                       'full TT478 response law, timing and win-carry scorer via the original TT537 point implementation.',
             retention_rule='Consider separate old-game retention only if full fresh panel improves median, registers more paired gains '
                            'than losses, does not reduce number reaching five, and neither width median regresses.',
             verification='Run original stock with adapter installed but forecaster disabled on assigned index 0 opening point. '
                          'Require bit-identical signed actions, native events and placements, per-even-image cumulative RGB hash, '
                          'camera public estimate and referee score. Recount every compared completed streak. Native state is audit only.')
    if PLAN.exists():
        if _read(PLAN)!=d:
            raise ValueError('Frozen TT541 registration changed')
    else:
        ROOT.mkdir(exist_ok=True);_write(PLAN,d)
    return parent


class LearnedCamera(BASE):
    """Keep exact TT537 clock accounting and stock observation."""
    model = None

    def __init__(self, rig, dt, dense):
        if dense:
            raise ValueError('TT541 cannot render odd clocks')
        super().__init__(rig,dt,False)
        self.transition = None if self.model is None else F.Transition(self.model)
        self.transition_cpu_ns = 0
        self.nonstock = []
        self.instances.append(self)

    def step(self,t,cam,q):
        public=super().step(t,cam,q)
        if self.transition is None:
            return public
        base,_,used,age,alt_age=public
        start=process_time_ns()
        x=self.transition.step(t,base,age)
        self.transition_cpu_ns+=process_time_ns()-start
        if x is base:
            return public
        if t%2==0 or self.count['rendered_1'] or used:
            raise ValueError('Learned readout modified original exposure clocks')
        self.nonstock.append(t)
        return base,x,used,age,alt_age


def actual_point(card,shot,j,count,model):
    class Active(LearnedCamera):
        instances = []
    Active.model=model
    with patch.object(S.V,'Interleaved',Active):
        out=S.point('stock',card,shot,j,count)
    if len(Active.instances)!=1:
        raise ValueError('Camera adapter not exercised exactly once')
    track=Active.instances.pop()
    if out['captures'].get('rendered_1',0) or out['captures']['rendered_0']!=(len(out['actions'])+1)//2:
        raise ValueError('Changed original render budget')
    out.update(half_frame_clocks=track.nonstock,half_frame_cpu_ns=track.transition_cpu_ns,
               half_frame_support=dict(track.transition.ticks) if track.transition else {})
    return out


def stock_tape(parent,i):
    f=S.dest(i,'stock');t=_read(f)
    if (t['protocol_sha256'],t['shutter_audit_sha256'],t['index'],t['role'])!=(_hash(S.PLAN),_hash(S.QUOTA),i,'stock'):
        raise ValueError('Wrong paired stock stream')
    S.match.verify_stream(t,parent,i)
    return f,t


def sentinel(parent):
    f,t=stock_tape(parent,0)
    if not t['points']:
        raise ValueError('Need first genuine stock point for disabled parity')
    expected=t['points'][0]
    a=actual_point(*S.match.serve(parent,0,0),0,0,None)
    keys=[*EXACT,'closing_count','terminal','reason','offers','counted_times','physical_s']
    if any(a[k]!=expected[k] for k in keys) or a['half_frame_clocks']:
        raise ValueError(f'Disabled parity failed: {[k for k in keys if a[k]!=expected[k]]}')
    from .tt19_view_full_game import digest_json
    d=dict(protocol_sha256=_hash(PLAN),parent_stock=str(f),parent_stock_sha256=_hash(f), index=0,
           ticks=len(a['actions']),even_frames=len(a['even']), exact={k:digest_json(a[k]) for k in keys})
    _write(SENTINEL,d);return d


def path(i):
    return ROOT / f'streak-{i:02d}-learned.json.gz'


def run(core,part,parts):
    parent=seal()
    if not 0<=part<parts:
        raise ValueError('Invalid shard')
    model=_read(F.MODEL)
    S.C.worker([core])
    if not SENTINEL.exists():
        if part:raise ValueError('Primary worker must establish the disabled sentinel first')
        s=sentinel(parent)
        print('TT541 exact disabled stock',s['ticks'],s['even_frames'],flush=True)
    s=_read(SENTINEL)
    if s['protocol_sha256']!=_hash(PLAN):
        raise ValueError('Different sentinel protocol')
    pins=dict(protocol_sha256=_hash(PLAN),stock_sentinel_sha256=_hash(SENTINEL),role='learned')
    for i in range(part,len(parent['assessment']),parts):
        f=path(i);d=_read(f) if f.exists() else dict(**pins,index=i,points=[],complete=False,returns=0)
        if d['index']!=i or any(d[k]!=v for k,v in pins.items()):
            raise ValueError('Different frozen streak')
        S.match.verify_stream(d,parent,i)
        while not d['complete']:
            j=len(d['points'])
            if j and d['points'][-1]['reason']=='timeout':
                raise ValueError('Actual timeout preserved')
            w=actual_point(*S.match.serve(parent,i,j),j,d['returns'],model)
            d['points'].append(w)
            d.update(complete=w['reason']=='arm_fault',returns=w['closing_count'])
            S.match.verify_stream(d,parent,i);_write(f,d)
            if w['reason']=='timeout':
                raise ValueError('Incomplete physical streak preserved')
        print('TT541 saved',i,parent['assessment'][i]['id'],
              'points',len(d['points']),'corrections',sum(len(q['half_frame_clocks']) for q in d['points']),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','play'));p.add_argument('--core',type=int,default=3)
    p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1)
    args=p.parse_args()
    if args.stage=='seal':seal()
    else:run(args.core,args.part,args.parts)
