"""CL1763. Active chronological play with transfer limited by requested revisions."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import proposal_calibration_screen as screen, prefix_calibration_native as first
from .proposal_calibration_screen import parent, policy, source, ROOT
from .prefix_calibration_native import cpu, read, write

PATH = ROOT/'games.json.gz'


def pool(index,original,legacy,earlier):
    data = first.pool(original,legacy,index)
    for role in first.ROLES:
        key = str(index)+'-'+role
        if key in earlier:
            g = earlier[key]
            assert all(original['points'][0][k]==g['points'][0][k] for k in ('card','shot'))
            data['first-'+role] = g
    return data


def signature(history):
    return dict(policy.scalar.describe(history.gain,history.n),judge=len(history.model.samples))


def main():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study, forecast_competition, forecast_competition_native

    if PATH.exists():
        raise FileExistsError(PATH)
    preview = json.loads(screen.SCREEN.read_text())
    assert preview['advance'] and all(source.digest(p)==h for p,h in preview['pins'].items())
    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {Path(__file__),screen.SCREEN,source.SOURCE,plan,first.PATH,parent.PATH,
             Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study,study.game,study.game.game,study.motor,study.revise,
        study.train,study.live,w,w.W,w.N,far,env,env.S.C,stand,stock,roi,roi.ROI,feed,
        forecast_competition,forecast_competition_native,source.pace_games_deck,first))
    ready = _read(plan)['ready']
    deck = study.train.load(source.pace_games_deck.DECK,files)['deck']
    files.update(study.train.ROOT/f'train-{j}.npz' for j in range(4))
    games = source.games()
    assert [g['points'][0]['card'] for g in games]==deck['assessment']
    legacy = read(parent.PATH)['branches']
    earlier = read(first.PATH)['branches']
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in sorted(files)}
    branches,rows = {},[]
    memories = {role:parent.History() for role in (*policy.ROLES,'unit')}

    def save(blocked=None):
        write(PATH,dict(ready=ready,pins=pins,rows=rows,branches=branches,blocked=blocked))

    def play(agent,i):
        fn = agent.step
        def bounded(*args):
            if cpu()>272:
                raise TimeoutError
            return fn(*args)
        agent.step = bounded
        points,count = [],0
        while True:
            card,shot = feed.serve(deck,i,len(points))
            p = study.game.game.point(arena,res,env,roi,agent,shot,card,ready,count,len(points),w.W)
            p.pop('times')
            points.append(p)
            count = p['closing_count']
            if p['reason']=='arm_fault':
                return dict(points=points,requests=agent.requests,returns=count,complete=True)

    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    with study.context(),stand.arena_context():
        env.S.C.worker([core])
        arena,res = env.S.M.WORLD[0]
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(arena),env.S.C.NEAR.local.partner.enabled([]):
            template = study.game.player(None,'carry')
            for modes,limit in [(policy.ROLES,229),(('unit',),249)]:
                for i,base in enumerate(games):
                    available = pool(i,base,legacy,earlier)
                    for name in policy.ROLES:
                        k = f'{i}-{name}'
                        if k in branches:
                            available[k] = branches[k]
                    new = False
                    for role in modes:
                        prior = memories[role]
                        mismatch = None
                        for key,g in available.items():
                            actor = policy.make(template,i,prior,role)
                            diff = parent.reissue(actor,g,ready)
                            if key=='ordinary':
                                mismatch = diff
                            if diff is None:
                                break
                        else:
                            if cpu()>limit:
                                return save([i,role,'launch'])
                            key = f'{i}-{role}'
                            actor = policy.make(template,i,prior,role)
                            print('begin',key,mismatch,round(cpu(),2),flush=True)
                            try:
                                g = play(actor,i)
                            except TimeoutError:
                                return save([i,role,'unfinished'])
                            for a,b in zip(base['points'],g['points']):
                                assert a['card']==b['card'] and a['shot']==b['shot']
                            available[key] = branches[key] = g
                            new = True
                        if mismatch is not None:
                            parent.check_prefix(base,g,mismatch)
                        policy.retain(prior,actor,role)
                        rows.append(dict(i=i,role=role,source=key,first=mismatch,kept=signature(prior)))
                        raw = [j+1 for j,r in enumerate(actor.requests) if r['revision'].get('decision',{}).get('use')]
                        print(i,role,key,g['returns'],base['returns'],raw,prior.n,round(cpu(),2),flush=True)
                    if new:
                        save()
            save()


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
    print(cpu())
