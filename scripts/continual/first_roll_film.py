"""CL070. Verified wrist-only replay, one release per setting, alternating twists."""
from contextlib import closing
from hashlib import sha256
from subprocess import PIPE, Popen
import sys
import numpy as np
from PIL import Image

from . import first_roll as job
from scripts.experimental import so101_replay_films as f


def stream(slot,twist,d):
    from scripts.experimental.so101_replay_capture import spectator,T
    from scripts.experimental.tt1061_wrist_bounce import WristWorld,_sight
    tape = d['trial']
    b,command = job.policy(T,d['limits'],d['act'],d['role'])
    with job.rig.assembly(twist):
        w = WristWorld(physics=job.PROFILES[slot],view='wrist')
    rgb = sha256()
    with closing(w),spectator(w.arena,True) as draw:
        w.reset(tape['seed'])
        seq = []
        for j,u in enumerate(tape['actions']):
            wrist = w.rgb()['wrist']
            rgb.update(wrist.tobytes())
            if not j:
                with np.load(job.ROOT/f'first-{slot}-{twist}.npz') as init:
                    np.testing.assert_array_equal(wrist,init['rgb'])
            a = _sight(wrist)
            sight = None if a is None else [*a.center,float(a.radius)]
            cmd = command(w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy(),sight)
            np.testing.assert_array_equal(cmd,u)
            if j%2==0:
                image,xy = draw()
                seq.append(dict(xy=xy))
                yield f.display(image,seq,j//2).resize((404,266)),Image.fromarray(wrist)
            w.step(cmd)
        assert w.record()==tape and job.state(b)==d['final']
        assert rgb.hexdigest()==d['rgb']


def frames(slot):
    twist = 1+slot%2
    roles = [('none','No correction',f.ORANGE),('carry','Table skill + adaptation',f.MINT),
             ('frozen','Table skill, frozen','#92caff')]
    info = job._read(job.ROOT/f'run-{slot}.json')
    assert all(job.digest(k)==h for k,h in info['pins'].items())
    data = [job._read(job.ROOT/f'{slot}-{twist}-{role}.json.gz') for role,_,_ in roles]
    clips = [list(stream(slot,twist,d)) for d in data]
    angle = np.rad2deg(job.rig.ANGLES[twist])
    gravity = job.PROFILES[slot]['gravity']
    for i in range(144):
        img,d = f.header('SO-101    /    First drop with a rotated racket',
                         f'SIMULATION    •    1×    /    CASE {slot+1} OF 4')
        f.label(d,20,76,f'Blade twist   {angle:+.1f}°       Gravity   {gravity:.2f}×       Same release across columns       No prior bounce trials',19,f.FOG)
        for k,(role,title,color) in enumerate(roles):
            left = 20+418*k
            row = data[k]['trial']
            view,wrist = clips[k][min(i,len(clips[k])-1)]
            f.label(d,left,120,title,23,color,True)
            img.paste(view,(left,144))
            img.paste(wrist.resize((224,168)),(left,430))
            f.label(d,left+238,457,'WRIST RGB',16,color,True)
            f.label(d,left+238,488,'Only camera',17)
            f.label(d,left+238,541,'Roll correction',17,f.FOG)
            correction = -np.rad2deg(.12*job.rel.STEP[data[k]['act']]) if k else 0.
            f.label(d,left+238,572,f'{correction:+.1f}°',23,'white',True)
            count = job.s.base.consecutive([j for j,t in data[k]['proof']['verified'] if t<=i/30+1.e-8])
            f.label(d,left,632,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(clips[k]):
                status = 'Still active at 4 s' if not row['reason'] else f"Lost at {row['ticks']/60:.2f} s"
                f.label(d,left,673,status+'   •   held',18,color,True)
        d.rectangle((20,703,20+1239*min(1.,i/120),707),fill=f.MINT)
        yield img


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    slot = int(sys.argv[1])
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p',f'/tmp/cl070-{slot}.mp4'],stdin=PIPE) as proc:
        for img in frames(slot):
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
