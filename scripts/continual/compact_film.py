"""Side-by-side replay of the first shifted CL018 release, after verification."""
from contextlib import closing
from hashlib import sha256
from subprocess import PIPE, Popen
import sys
import numpy as np
from PIL import Image

from .compact_endurance import ROOT, s, read, digest
from scripts.experimental import so101_replay_films as f


def stream(role):
    from scripts.experimental.so101_replay_capture import spectator, T
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld, _sight
    path = ROOT/f'shift-0-{role}.json.gz'
    data, first = read(path), read(s.ROOT/path.name)
    assert digest(path) == read(ROOT/'results.json')['pins'][str(path)]
    assert digest(s.ROOT/path.name) == data['source']
    seed, physics = read(s.PLAN)['jobs'][0]
    tape = data['trial']
    actor, command, _ = s.policy(T, first['limits'], role)
    with longer_neck():
        w = WristWorld(physics=physics, view='wrist')
    rgb = sha256()
    with closing(w), spectator(w.arena, True) as draw:
        w.reset(seed)
        seq = []
        for j, u in enumerate(tape['actions']):
            if j == len(first['history']):
                assert rgb.hexdigest() == first['rgb']
                rgb = sha256()
            wrist = w.rgb()['wrist']
            rgb.update(wrist.tobytes())
            a = _sight(wrist)
            sight = None if a is None else [*a.center, float(a.radius)]
            cmd = command(w.arena.joints.copy(), w.arena.data.ctrl[w._axes].copy(), sight)
            np.testing.assert_array_equal(cmd, u)
            if j % 2 == 0:
                image, xy = draw()
                seq.append(dict(xy=xy))
                count = s.base.consecutive([i for i, t in data['proof']['verified'] if t <= j/60+1e-8])
                yield (f.display(image, seq, j//2).resize((612,402)), Image.fromarray(wrist),
                       count, actor.bounce.state(), tape['ticks'])
            w.step(cmd)
        assert w.record() == tape and actor.bounce.state() == data['final']
        assert rgb.hexdigest() == (first if not data['history'] else data)['rgb']


def frames():
    frozen = iter(list(stream('static')))  # Keep a single active EGL world.
    for i, current in enumerate(stream('ramp')):
        still = next(frozen, None)
        if still is not None:
            last = still
        img, d = f.header('Compact wrist camera    /    First drop', 'SO-101    •    SIMULATION    /    1×')
        for j,(row,title,color) in enumerate(((current,'Online updates',f.MINT),(last,'Updates blocked',f.ORANGE))):
            left = 20 + 628*j
            view, wrist, count, state, ticks = row
            f.label(d,left,93,title,24,color,True)
            f.label(d,left+612,93,f'{count} flights',24,'white',True,'rm')
            img.paste(view,(left,118))
            img.paste(wrist.resize((192,144)),(left,535))
            f.label(d,left+211,558,'WRIST RGB   /   ONLY CAMERA INPUT',16,color,True)
            f.label(d,left+211,603,f"Gravity estimate    {state['g']:.2f} m/s²",20)
            f.label(d,left+211,647,f"Height updates     {state['trials']}",20)
            if j and still is None:
                d.rectangle((left,463,left+611,519), fill=f.DUSK)
                f.label(d,left+306,491,f'Dropped at {ticks/60:.2f} s    •    frame held',21,color,True,'mm')
        f.label(d,1260,695,f'{i/30:.1f} s',16,f.FOG,True,'rm')
        d.rectangle((20,708,20+1239*(i+1)/360,711),fill=f.MINT)
        yield img
    assert next(frozen,None) is None and i == 359


if __name__ == '__main__':
    sys.setrecursionlimit(5000)
    output = ROOT/'compact.mp4'
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(output)], stdin=PIPE) as proc:
        for img in frames():
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
