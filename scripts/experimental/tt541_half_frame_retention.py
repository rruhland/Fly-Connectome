"""Play the frozen learned readout on all 24 pre-existing TT489/TT503 starts."""
from argparse import ArgumentParser
from pathlib import Path

from . import tt541_half_frame_streaks as G, tt541_half_frame_report as R, tt542_shutter_retention as T
from .tt4_transfer_trial import _hash, _read, _write


ROOT=G.ROOT/'retention'
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
S=G.S


def seal():
    fresh=_read(R.RESULT)
    if fresh['plan_sha256']!=_hash(G.PLAN) or not fresh['retention']['earned']:
        raise ValueError('No sealed fresh panel passed the retention condition')
    prior=T.seal()
    native=_read(T.SENTINEL)
    if native['protocol_sha256']!=_hash(T.PLAN) or not all(native['exact'].values()):
        raise ValueError('Shared TT542 retained stock native replay did not verify')
    paths=[Path(__file__),T.PLAN,T.ORIGIN,T.SENTINEL,G.PLAN,R.RESULT,Path(G.__file__),
           G.F.MODEL,*[T.stock(i) for i in range(24)]]
    d=dict(schema='tt541-paid-old-roster-learned-retention',
           pins={str(f):_hash(f) for f in paths}, source_plan=str(T.ORIGIN),
           assessment=prior['assessment'],shots=prior['shots'],
           continuation_ids=prior['continuation_ids'],seed=prior['seed'],
           scope='All 24 retained TT489/TT503 designated old paid starts and exact reserve serves, same as TT542. '
                 'Retrospective protection, not new transfer. No weights, surface or gates changed. Original old '
                 'stock tapes validated by shared TT542 signed physical sentinel; no raw RGB or latency in old archive.')
    if PLAN.exists() and _read(PLAN)!=d:
        raise ValueError('Different frozen retained inputs')
    ROOT.mkdir(exist_ok=True);_write(PLAN,d);return d


def output(i):return ROOT/f'streak-{i:02d}-learned.json.gz'


def run(core):
    p=seal();S.C.worker([core]);m=_read(G.F.MODEL)
    for i in range(24):
        f=output(i)
        d=_read(f) if f.exists() else dict(protocol_sha256=_hash(PLAN),index=i,role='learned',
                                       points=[],complete=False,returns=0)
        if d['protocol_sha256']!=_hash(PLAN) or d['index']!=i:
            raise ValueError('Different retained streak resume')
        S.match.verify_stream(d,p,i)
        while not d['complete']:
            j=len(d['points'])
            if j and d['points'][-1]['reason']=='timeout':
                raise ValueError('Actual timeout preserved')
            z=G.actual_point(*S.match.serve(p,i,j),j,d['returns'],m)
            d['points'].append(z)
            d.update(complete=z['reason']=='arm_fault',returns=z['closing_count'])
            S.match.verify_stream(d,p,i);_write(f,d)
            if z['reason']=='timeout':raise ValueError('Actual timeout preserved')
        print('TT541 retained',i,p['assessment'][i]['id'],d['returns'],len(d['points']),flush=True)


def comparable(rows):
    # Older retained original has no even RGB/time or actual acquisition clock
    # rows. Keep the matching independent native legal receives and commands.
    return [dict(d,points=[dict(p,even=[],captures={}) for p in d['points']]) for d in rows]


def report():
    p=seal();A=[];B=[];sources={}
    for i in range(24):
        x,y=T.stock(i),output(i);a,b=_read(x),_read(y)
        for r in (a,b):
            if not r['complete']:raise ValueError('Incomplete retained native streak')
            S.match.verify_stream(r,p,i)
        if b['protocol_sha256']!=_hash(PLAN) or b['index']!=i:
            raise ValueError('Different retained condition')
        sources.update({str(x):_hash(x),str(y):_hash(y)})
        A.append(a);B.append(b)
    a,b=comparable(A),comparable(B)
    pair=R.R.pair(a,b)
    pair.pop('even_public_and_RGB_frames_before_action_exact')
    roles={}
    for k,rows in [('stock',a),('learned',B)]:
        z={part:R.R.scores(x) for part,x in [('all',rows),('compact',rows[::2]),('lateral',rows[1::2])]}
        if k=='stock':
            for q in z.values():
                for f in ('exposures_even','exposures_odd','new_odd_selected'):
                    q.pop(f)
        roles[k]=z
    r=dict(source_hashes=sources,retention_plan_sha256=_hash(PLAN),roles=roles,paired=pair,
           timing_learned_only=R.R.timings(B),learned_compute=R.specialized(B))
    _write(RESULT,r)
    for k,z in roles.items():
        print(k,{j:[q['legal'],q['median'],q['zeros'],q['at_least_5']] for j,q in z.items()},flush=True)
    print(pair['wins'],pair['losses'],pair['ties'],pair['exact_receives'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','play','report'))
    cli.add_argument('--core',type=int,default=3);args=cli.parse_args()
    if args.stage=='seal':seal()
    elif args.stage=='play':run(args.core)
    else:report()
