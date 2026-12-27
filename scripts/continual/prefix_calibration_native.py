"""CL1757. Test the two persistence-matched players on chronological native games."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import prefix_calibration_screen as check
from .prefix_calibration_screen import policy, source, ROOT, parent
from .forecast_competition_native import cpu, write, read

PATH = ROOT/'games.json.gz'
ROLES = ('early','omit')


def pool(original,legacy,index):
    rows = {'ordinary':original}
    name = str(index)+'-early'
    if name in legacy:
        old = legacy[name]
        assert all(old['points'][0][k]==original['points'][0][k] for k in ('card','shot'))
        rows['legacy'] = old
    return rows


def main():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study, forecast_competition, forecast_competition_native

    if PATH.exists():
        raise FileExistsError(PATH)
    preview = json.loads(check.SCREEN.read_text())
    assert preview['advance'] and all(source.digest(p)==h for p,h in preview['pins'].items())
    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {Path(__file__),check.SCREEN,source.SOURCE,plan,Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study,study.game,study.game.game,study.motor,study.revise,
        study.train,study.live,w,w.W,w.N,far,env,env.S.C,stand,stock,roi,roi.ROI,feed,
        forecast_competition,forecast_competition_native,source.pace_games_deck,
        policy,parent,parent.learner,parent.learner.cal))
    ready = _read(plan)['ready']
    deck = study.train.load(source.pace_games_deck.DECK,files)['deck']
    files.update(study.train.ROOT/f'train-{j}.npz' for j in range(4))
    roster = source.games()
    assert [g['points'][0]['card'] for g in roster]==deck['assessment']
    legacy = read(parent.PATH)['branches']
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in sorted(files)}
    branches,rows = {},[]
    memories = {role:parent.History() for role in ROLES}

    def save(blocked=None):
        write(PATH,dict(ready=ready,pins=pins,rows=rows,branches=branches,blocked=blocked))

    def play(agent,i):
        fn = agent.step
        def bounded(*args):
            if cpu()>425:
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
            for i,base in enumerate(roster):
                available = pool(base,legacy,i)
                for role in ROLES:
                    prior = memories[role]
                    first = None
                    for key,g in available.items():
                        agent = parent.make(template,i,prior,role)
                        mismatch = parent.reissue(agent,g,ready)
                        if key=='ordinary':
                            first = mismatch
                        if mismatch is None:
                            break
                    else:
                        if cpu()>380:
                            return save([i,role,'launch'])
                        key = f'{i}-{role}'
                        agent = parent.make(template,i,prior,role)
                        print('begin',key,first,round(cpu(),2),flush=True)
                        try:
                            g = play(agent,i)
                        except TimeoutError:
                            return save([i,role,'unfinished'])
                        for a,b in zip(base['points'],g['points']):
                            assert a['card']==b['card'] and a['shot']==b['shot']
                        available[key] = branches[key] = g
                    if first is not None:
                        parent.check_prefix(base,g,first)
                    policy.retain(prior,agent)
                    kept = policy.describe(prior.gain,prior.n)
                    rows.append(dict(i=i,role=role,source=key,first=first,kept=kept))
                    raw = [j+1 for j,r in enumerate(agent.requests) if r['revision'].get('decision',{}).get('use')]
                    print(i,role,key,g['returns'],base['returns'],raw,kept['n'],round(kept['estimate'],6),
                          round(cpu(),2),flush=True)
                if any(r['source'] in branches for r in rows[-2:]):
                    save()
            save()


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
    print(cpu())
