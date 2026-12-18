"""Spectator-only views of the negative and positive tool transfers in CL477/478."""
from contextlib import ExitStack
from pathlib import Path
from subprocess import PIPE, Popen
from unittest.mock import patch
import os
import sys
import numpy as np
from . import switch_memory as job, transfer_audit as audit

ROOT = job.ROOT
SOURCE = job.study.ROOT
OUTPUT = ROOT/'first-drops.mp4'
CASES = [(SOURCE, 'none', 'No correction', '#ffbd75'),
         (ROOT, 'all', 'Mixed table history', '#8acaff'),
         (SOURCE, 'success', 'One legal shot', '#6ce3cc')]


def capture(stack, data):
    from scripts.experimental import tt19_so101 as robot, so101_replay_films as film
    from scripts.experimental.so101_replay_capture import spectator
    from scripts.experimental.tt1060_bounce_world import CENTER
    from . import achieved_drop as base
    case = job.study.Other(**data['case'])
    with patch.object(robot, '_BLADE_TWIST', robot._BLADE_TWIST+np.deg2rad(data['twist'])):
        world, _, _ = job.study.test.trials.worlds(stack, base, case, Path(os.environ['WRIST_PROFILE']), data['rig'])
    assert base.digest(Path(os.environ['WRIST_PROFILE'])) == data['profile_sha256']
    arena = world.arena
    def release():
        offset, velocity = case.start()
        arena.ball[:] = CENTER+offset
        arena.velocity[:] = velocity
    with patch.object(arena, '_opening', release):
        world.reset(case.seed)
    tape = data['record']['tape']
    frames, seq = [], []
    with spectator(arena, True) as draw:
        for t, u in enumerate(tape['actions']):
            world.step(u)
            if t%2==1 or t+1==len(tape['actions']):
                image, xy = draw()
                seq.append(dict(xy=xy))
                frames.append(film.display(image, seq, len(seq)-1).resize((400, 263)))
    result = world.record()
    assert all(result[k]==v for k, v in tape.items() if k not in ('observed', 'rgb_sha256'))
    return frames


def segment(slot):
    from scripts.experimental import so101_replay_films as film
    views = []
    for folder, name, title, color in CASES:
        data, (n, _, _) = audit.load(folder/f'{name}-{slot}.json.gz')
        with ExitStack() as stack:
            frames = capture(stack, data)
        tape = data['record']['tape']
        paid = [e['time'] for e in tape['events'] if e['kind']=='bounce' and e['index']<=n]
        assert len(paid) == n
        views.append((title, color, frames, tape, paid))
        print(slot, name, len(frames), n, flush=True)
    duration = max(len(v[2]) for v in views)
    for j in range(duration+20):
        image, draw = film.header('SO-101    /    First drop after table tennis', 'SIMULATION     •     HALF SPEED')
        film.label(draw, 22, 91, f"Racket rotation   {data['twist']:+.1f}°       /       Same release, cameras and physics in all three runs", 22, film.FOG)
        for c, (title, color, frames, tape, paid) in enumerate(views):
            x = 22+418*c
            film.label(draw, x, 157, title, 23, color, True)
            image.paste(frames[min(j, len(frames)-1)], (x, 190))
            count = sum(t <= (j+1)/30+1.e-8 for t in paid)
            film.label(draw, x, 506, f"{count} qualifying flight{'s' if count!=1 else ''}", 25, 'white', True)
            end = j+1>=len(frames)
            status = (('Lost' if tape['reason'] else 'Time limit') + f" at {tape['ticks']/60:.2f} s   •   held"
                      if end else f"Playing     {(j+1)/30:.2f} s")
            film.label(draw, x, 554, status, 19, color)
        film.label(draw, 22, 624, 'The mixed history ends with two missed returns after a tool change. The arm learns from the visible impact.', 20, film.FOG)
        film.label(draw, 22, 661, 'Only consecutive qualifying flights count. Play can continue after the first short flight.', 20, film.FOG)
        draw.rectangle((22, 698, 22+1236*min(1., (j+1)/duration), 702), fill=film.MINT)
        yield image


def render():
    sys.setrecursionlimit(6000)
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','15','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','2',
                '-pix_fmt','yuv420p','-movflags','+faststart',str(OUTPUT)], stdin=PIPE) as proc:
        for slot in (1, 2):
            for frame in segment(slot):
                proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoder failed')


if __name__ == '__main__':
    render()
