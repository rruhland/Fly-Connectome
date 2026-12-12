"""Return to four mixed matches on the same hardware with and without the bounce switch."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1295_coupled_shift as A, tt1286_court_games as M
from . import tt1205_blocked_feed as score
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,J,B,H,D = A.O.T,A.J,A.B,A.H,A.D
G = M.N.G
ROOT = Path('artifacts/tt1296_shared_revisit')
PLAN = ROOT/'protocol.json'
DROP = A.ROOT/'hybrid-carry.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    z = _read(DROP)
    assert z['before']==_read(A.END)['end'] and z['before']['table']==z['after']['table']
    assert z['after']['bounce']['trials']>0
    files = [DROP,A.END,A.PLAN,Path(A.__file__),M.PLAN,Path(M.S.__file__),Path(M.W.__file__),
             Path(T.__file__),Path(score.__file__),Path(__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        indices=list(range(4)),method='Four complete games on the first TT1286 historical '
        'assignments with TT1285 opponent. Corrected shared 134 degree rig, '
        'TT1265 hybrid tracker, public TT937 motor and TT1290 carried table memory. '
        'Load preceding and subsequent checkpoints of the same hybrid TT1295 drop '
        'into independent players. Compare all images by digest, commands, '
        'placements, events, table updates and physical scores after task switch. '
        'Check separate preservation of bounce memory. Reissue all shared '
        'commands on a separate court. Never treat these as fresh.'))


@contextmanager
def opponent(a):
    # Only patch the partner, avoiding any override of the TT937 table player.
    with (patch.object(G.P,'family',G.Z.family),G.P.broadened(a),
          patch.object(G.S.M.C.core,'draw',G.P.draw),M.S.enabled(a)):
        yield


def game(venue,m,deck,i):
    a = venue[0]
    before = m.checkpoint()
    g = dict(index=i,points=[],returns=0,complete=False)
    while not g['complete']:
        with T.C.S.C.NEAR.local.partner.enabled([]):
            pt = T.point(venue,m,deck,i,len(g['points']),g['returns'])
            placements = a.point_placements()
            assert pt['placements']==digest_json(placements)
            pt['placements'] = placements
            assert not score.blocked(pt)
        g['points'].append(pt)
        g.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
    assert T.race.match.verify_stream(g,deck,i)==g['returns']
    M.S.check_game(g)
    end = m.checkpoint()
    assert end['bounce']==before['bounce']
    return dict(g,table=end['table'])


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC)):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        venue[0].max_steps = 1000000
        w = D.make_world('geared',view='hybrid')
        try:
            A.X.U.configure(w,venue)
            start = _read(DROP)
            deck = _read(M.PLAN)['deck']
            players = [A.player(w,venue[3],'hybrid',start[k],'carry') for k in ('before','after')]
            assert players[0].bounce.trials==0 and players[1].bounce.trials>0
            for i in p['indices']:
                with opponent(venue[0]):
                    prior = game(venue,players[0],deck,i)
                with opponent(venue[0]):
                    after = game(venue,players[1],deck,i)
                assert prior==after
                f = ROOT/f'pair-{i:02}.json.gz'
                _write(f,dict(protocol=_hash(PLAN),game=after,control=digest_json(prior),
                              bounce=players[1].bounce.state()))
                print(i,after['returns'],flush=True)
        finally:
            w.close()


def witness():
    p = _read(PLAN)
    ready = _read(T.C.S.C.NEAR.source.PLAN)['ready']
    rows,games = [],[]
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.board.builder(B.SPEC),T.C.S.C.speed.fast_court(),M.W.W.court(ready) as (a,_),
          opponent(a),T.C.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for i in p['indices']:
            f = ROOT/f'pair-{i:02}.json.gz'
            d = _read(f)
            g = d['game']
            assert d['protocol']==_hash(PLAN) and d['control']==digest_json(g)
            assert d['bounce']==_read(DROP)['after']['bounce']
            count = 0
            for pt in g['points']:
                result = M.W.replay(a,pt,count)
                count = result['count']['closing']
                rows.append(dict(index=i,digest=_hash(f),**result))
            assert count==g['returns']
            games.append(g)
    metrics = M.N.L.metrics
    switches = metrics.summarize(metrics.records(games))
    report = dict(protocol=_hash(PLAN),scores=[g['returns'] for g in games],switches=switches,
        steps=sum(r['steps'] for r in rows),contacts=sum(r['contacts'] for r in rows),proofs=rows)
    _write(ROOT/'summary.json',report)
    print(report['scores'],report['steps'],switches['multiple'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
