"""Render the three public methods on all four CL038 first drops."""
from contextlib import closing
from hashlib import sha256
from subprocess import PIPE, Popen
import sys
import numpy as np
from PIL import Image

from . import visual_transfer as job
from scripts.experimental import so101_replay_films as f


def stream(role,slot):
    from scripts.experimental.so101_replay_capture import spectator, T
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld, _sight
    path = job.ROOT/f'{role}-{slot}.json.gz'
    data = job.read(path)
    assert job.digest(path)==job.read(job.ROOT/'results.json')['pins'][str(path)]
    tape = data['trial']
    actor,command = job.policy(T,data['limits'],np.array(data['estimate']))
    with longer_neck():
        w = WristWorld(physics=job.PROFILES[slot],view='wrist')
    job.setup_camera(w,job.v.rotation(slot))
    rgb = sha256()
    with closing(w), spectator(w.arena,True) as draw:
        w.reset(tape['seed'])
        seq = []
        for j,u in enumerate(tape['actions']):
            wrist = w.rgb()['wrist']
            rgb.update(wrist.tobytes())
            a = _sight(wrist)
            sight = None if a is None else [*a.center,float(a.radius)]
            cmd = command(w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy(),sight)
            np.testing.assert_array_equal(cmd,u)
            if j%2==0:
                image,xy = draw()
                seq.append(dict(xy=xy))
                yield f.display(image,seq,j//2).resize((404,266)),Image.fromarray(wrist)
            w.step(cmd)
        assert w.record()==tape and actor.bounce.state()==data['final']
        assert rgb.hexdigest()==data['rgb']


def frames(slot):
    scores = job.read(job.ROOT/'results.json')['rows']
    roles = [('nominal','Original alignment',f.ORANGE),('carry','Learned during table tennis',f.MINT),
             ('first','Updated at release','#92caff')]
    clips = [list(stream(role,slot)) for role,_,_ in roles]
    data = [job.read(job.ROOT/f'{role}-{slot}.json.gz') for role,_,_ in roles]
    angle = np.linalg.norm(job.v.DEGREES[slot])
    gravity = job.PROFILES[slot]['gravity']
    for i in range(144):
        img,d = f.header('SO-101    /    First drop after a camera shift',
                         f'SIMULATION    •    1×    /    CASE {slot+1} OF 4')
        f.label(d,20,76,f'Lens rotation   {angle:.1f}°       Gravity   {gravity:.2f}×       Same release and physics across columns',19,f.FOG)
        for k,(role,title,color) in enumerate(roles):
            left = 20+418*k
            row = scores[role][slot]
            view,wrist = clips[k][min(i,len(clips[k])-1)]
            f.label(d,left,120,title,23,color,True)
            img.paste(view,(left,144))
            img.paste(wrist.resize((224,168)),(left,430))
            f.label(d,left+238,457,'WRIST RGB',16,color,True)
            f.label(d,left+238,488,'Only camera',17)
            f.label(d,left+238,541,'Angle error',17,f.FOG)
            f.label(d,left+238,572,f"{row['angle_deg']:.2f}°",23,'white',True)
            count = job.s.base.consecutive([j for j,t in data[k]['proof']['verified'] if t<=i/30+1e-8])
            f.label(d,left,632,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(clips[k]):
                assert count==row['consecutive']
                reason = {None:'Still active at 4 s','drop':'Drop','rim_or_underside':'Rim or underside'}
                status = reason[row['reason']]
                if row['reason']:
                    status += f" at {row['ticks']/60:.2f} s"
                f.label(d,left,673,status+'   •   held',18,color,True)
        d.rectangle((20,703,20+1239*min(1.,i/120),707),fill=f.MINT)
        yield img


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    slot = int(sys.argv[1])
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p',f'/tmp/cl038-{slot}.mp4'],stdin=PIPE) as proc:
        for img in frames(slot):
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
