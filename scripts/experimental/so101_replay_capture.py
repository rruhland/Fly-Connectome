"""Reissue selected saved actions in native physics. All display data are offline."""
from bisect import bisect_right
from contextlib import closing, contextmanager, ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np

if __name__ == '__main__':
    sys.setrecursionlimit(5000)

from . import tt1054_wrist_streaks as H, tt2366_native_reach as N, tt2380_wrist_timing as T
from .tt4_transfer_trial import _read, _hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts')
TABLE = dict(standard=('tt905_confirmation/carry-02', 1, 960),
             hybrid=('tt1054_wrist_streaks/online-03', 0, None),
             wrist=('tt2256_wrist_cross/game-2', 0, None))
for index in (3, 6, 1):
    TABLE[f'rapid{index}'] = (f'tt2290_live_relative/relative/online/fixed-{index:02}', 0, None)


@contextmanager
def spectator(a, drop):
    m = a.model
    cfg = m.vis.global_
    old = cfg.offwidth, cfg.offheight, m.vis.quality.offsamples
    cfg.offwidth, cfg.offheight, m.vis.quality.offsamples = 864, 568, 0
    try:
        renderer = mj.Renderer(m, height=568, width=864)
    finally:
        cfg.offwidth, cfg.offheight, m.vis.quality.offsamples = old
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [0., -1.20, 1.08] if drop else [0., -.06, 1.02]
    camera.distance, camera.azimuth, camera.elevation = (1.04, 25, -12) if drop else (3.64, 19, -25)

    def draw():
        mj.mj_kinematics(m, a.data)
        mj.mj_camlight(m, a.data)
        renderer.update_scene(a.data, camera=camera)
        scene = renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        # Mark the ball for spectators only. No overlays are fed to the controller.
        c = mj.mjv_averageCamera(*scene.camera)
        v = np.array(a.ball[:3]) - c.pos
        scale = 568 * c.frustum_near / ((c.frustum_top - c.frustum_bottom) * (v @ c.forward))
        xy = [432 + scale * (v @ np.cross(c.forward, c.up)), 284 - scale * (v @ c.up)]
        return renderer.render(), [float(k) for k in xy]

    with closing(renderer):
        yield draw


@contextmanager
def table_world(key, slot):
    with ExitStack() as stack:
        if key == 'wrist':
            env, _ = stack.enter_context(T.A.W.X.A.G.rig.setup(slot, 'common134'))
            a = env[0]
            def eyes():
                return {'wrist': a.render_wrist()}
        elif key == 'hybrid':
            a, pair, *_ = stack.enter_context(H.C.world(slot))
            def eyes():
                return H.C.capture(pair)
        else:
            if key == 'standard':
                H.C.S.C.worker([slot])
                a = H.C.S.M.WORLD[0][0]
                stack.enter_context(patch.object(H.C.S.M.C.core, 'draw', H.C.source.E.W.A.DRAW))
            else:
                a, _, _ = N.S.L.setup(slot)
                stack.enter_context(N.P.T.course(a))
                stack.enter_context(N.V.Z.enabled(a))
            stack.callback(H.C.S.C.BACKEND[0].__exit__, None, None, None)
            stack.callback(H.C.S.M.WORLD[1].__exit__, None, None, None)
            pair = stack.enter_context(closing(H.C.StereoRenderer(a)))
            eyes = pair.capture
        stack.enter_context(N.P.S.C.NEAR.local.partner.enabled([]))
        a.max_steps = 1000000
        yield a, eyes


def table(key, folder, slot):
    path, index, stop = TABLE[key]
    src = ROOT / (path + '.json.gz')
    p = _read(src)['points'][index]
    actions = p['actions'][:stop]
    frames, rgb = [], sha256()
    with table_world(key, slot) as (a, eyes), spectator(a, False) as draw:
        a.launch(p['shot'], card=p['card'])
        a.partner.reset(seed=p['card']['seed'])
        for j, u in enumerate(actions):
            if j % 2 == 0:
                views = eyes()
                for im in views.values():
                    rgb.update(im.tobytes())
                image, xy = draw()
                np.savez(folder/f'{j:04}.npz', view=image, **views)
                frames.append(dict(t=j, xy=xy, count=bisect_right(p['counted_times'], a.data.time+1e-8)))
            end, cap, _ = H.C.O.advance(a, u)
            assert not cap and end == (j+1 == len(p['actions']))
            if j % 120 == 0:
                print(key, j, flush=True)
        expected = p['events'] if stop is None else [e for e in p['events'] if e['step'] <= stop]
        assert digest_json(a.events) == digest_json(expected)
        if stop is None:
            placements = p['placements']
            assert digest_json(a.point_placements()) == (placements if isinstance(placements,str) else digest_json(placements))
            assert frames[-1]['count'] == len(p['counted_times'])
        if 'rgb' in p:
            assert rgb.hexdigest() == p['rgb']
    return dict(source=str(src), sha256=_hash(src), launch=p['card']['id'], point=index,
                commands=len(actions), events=digest_json(expected), frames=frames, rgb_checked='rgb' in p)


def bounce(key, folder, slot):
    E = T.E
    profile, role = key.split('-')
    src = T.path(profile, role)
    saved = _read(src)
    t = saved['trial']
    frames, rgb = [], sha256()
    nominal, _ = T.A.cameras()
    with (E.J.G.longer_neck(), patch.object(E.B.board, 'drawing', E.H.B.drawing),
          E.B.env(slot) as (venue, hw), E.B.board.builder(E.B.SPEC),
          patch.object(E.D, 'PROFILES', T.PROFILES),
          closing(E.D.make_world(profile, view='wrist')) as w):
        assert hw == saved['hardware']
        E.A.X.U.configure(w, venue)
        actor = T.actor(nominal, w.limits, role)
        assert actor.bounce.state() == saved['before'] and not saved['before']['trials']
        w.reset(t['seed'])
        actor.begin('bounce')
        with spectator(w.arena, True) as draw:
            for j, u in enumerate(t['actions']):
                views = w.rgb()
                rgb.update(views['wrist'].tobytes())
                cmd = actor.step(views, w.arena.joints.copy(), w.arena.data.ctrl[w._axes].copy())
                np.testing.assert_array_equal(cmd, u)
                if j % 2 == 0:
                    image, xy = draw()
                    np.savez(folder/f'{j:04}.npz', view=image, **views)
                    count = sum(e['kind']=='bounce' and e['step'] <= j for e in t['events'])
                    frames.append(dict(t=j, xy=xy, count=count, **actor.bounce.state()))
                done = w.step(cmd)
                assert not done or j+1 == t['ticks']
                if j % 120 == 0:
                    print(key, j, flush=True)
        assert rgb.hexdigest() == saved['rgb']
        assert actor.bounce.state() == saved['final']
        actual = w.record()
        assert all(actual[k] == t[k] for k in t.keys()-{'observed','rgb_sha256'})
        # The last 30 Hz display interval also includes the final 60 Hz command.
        frames[-1]['count'] = T.F.B.count(t)
        assert frames[-1]['count'] == t['score']
    return dict(source=str(src), sha256=_hash(src), commands=t['ticks'], events=digest_json(t['events']),
                frames=frames, rgb_checked=True, final=saved['final'])


def linked(dest, slot):
    """Use the same CameraPlayer through the final TT1290 game and TT1295 drop."""
    study = T.E.A
    session = _read(study.END)
    previous = _read(study.O.ROOT/'oblique-04.json.gz')['end']
    source = study.ROOT/'hybrid-carry.json.gz'
    drop = _read(source)
    plan = _read(study.PLAN)
    assert session['before'] == digest_json(previous)
    assert session['end'] == drop['before'] and drop['before']['bounce']['trials'] == 0
    assert len(session['points']) == 1

    with (study.J.G.longer_neck(), patch.object(study.B.board,'drawing',study.H.B.drawing),
          study.B.env(slot) as (venue, _), study.B.board.builder(study.B.SPEC),
          patch.object(study.D, 'PROFILES', {'coupled':study.PHYSICS}),
          closing(study.D.make_world('coupled',view='hybrid')) as world):
        study.X.U.configure(world,venue)
        player = study.player(world, venue[3], 'hybrid', previous, 'carry')
        step = player.step
        venue[0].max_steps = 1000000
        for name, src, arena in [('last-game',study.END,venue[0]), ('first-drop',source,world.arena)]:
            folder = dest/name
            folder.mkdir(exist_ok=True, parents=True)
            is_drop = name == 'first-drop'
            record = drop['trial'] if is_drop else session['points'][0]
            tick = 0
            rows = []
            with spectator(arena, is_drop) as draw:
                def observe(views, q, ref):
                    nonlocal tick
                    u = step(views, q, ref)
                    np.testing.assert_array_equal(u,record['actions'][tick])
                    if tick % 2 == 0:
                        view, xy = draw()
                        np.savez(folder/f'{tick:04}.npz', view=view, **views)
                        if is_drop:
                            count = sum(e['kind']=='bounce' and e['step']<=tick for e in record['events'])
                            rows.append(dict(t=tick, xy=xy, count=count, **player.bounce.state()))
                        else:
                            count = bisect_right(record['counted_times'],arena.data.time+1e-8)
                            rows.append(dict(t=tick, xy=xy, count=count))
                    tick += 1
                    if tick % 240 == 0:
                        print(name,tick,flush=True)
                    return u

                player.step = observe
                if is_drop:
                    actual,rgb = study.drop(world,player,plan['seed'],plan['cap'])
                    assert rgb==drop['rgb'] and digest_json(actual)==digest_json(record)
                    assert player.checkpoint()==drop['after']
                    assert rows[-1]['count']==T.F.B.count(actual)
                else:
                    with H.C.S.C.NEAR.local.partner.enabled([]):
                        actual = study.O.T.point(venue,player,_read(study.O.PLAN)['deck'],5,0,0)
                    assert digest_json(actual)==digest_json(record)
                    assert player.checkpoint()==drop['before']
            info = dict(source=str(src),sha256=_hash(src),commands=tick,events=digest_json(record['events']),
                        frames=rows,rgb_checked=True,shared_checkpoint=digest_json(drop['before']))
            (folder/'capture.json').write_text(json.dumps(info,allow_nan=False))
            print(name, 'verified', flush=True)


if __name__ == '__main__':
    dest, core, *keys = sys.argv[1:]
    for name in keys:
        if name == "linked":
            linked(Path(dest), int(core))
            continue
        output = Path(dest)/name
        output.mkdir(parents=True, exist_ok=True)
        data = (table if name in TABLE else bounce)(name, output, int(core))
        (output/'capture.json').write_text(json.dumps(data, allow_nan=False))
        print(name, 'verified', flush=True)
