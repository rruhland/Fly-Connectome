"""CL086. Compare first drops on the same tool with matched wrist-camera replays."""
from contextlib import closing
from hashlib import sha256
from subprocess import PIPE,Popen
import sys
import numpy as np
from PIL import Image
from . import table_drop as job
from scripts.experimental import so101_replay_films as f


def stream(slot,d):
    from scripts.experimental.so101_replay_capture import spectator,T
    from scripts.experimental.tt1061_wrist_bounce import WristWorld,_sight
    with job.old.controller(d['amount']):
        b,command = job.j.policy(T,d['limits'],d['act'],d['role'])
        with job.old.scene(slot):
            w = WristWorld(physics=job.PROFILES[slot],view='wrist')
        rgb = sha256()
        with closing(w),spectator(w.arena,True) as draw:
            w.reset(d['trial']['seed'])
            seq = []
            for j,u in enumerate(d['trial']['actions']):
                wrist = w.rgb()['wrist']
                rgb.update(wrist.tobytes())
                a = _sight(wrist)
                sight = None if a is None else [*a.center,float(a.radius)]
                cmd = command(w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy(),sight)
                np.testing.assert_array_equal(cmd,u)
                if j%2==0:
                    image,xy = draw()
                    seq.append(dict(xy=xy))
                    yield f.display(image,seq,j//2).resize((404,266)),Image.fromarray(wrist).resize((224,168))
                w.step(cmd)
            assert w.record()==d['trial'] and job.j.state(b)==d['final'] and rgb.hexdigest()==d['rgb']


def render(slot):
    roles = [('zero','No table memory',f.ORANGE),('faults','Table faults only','#94caff'),
             ('carry','All table feedback',f.MINT)]
    meta = job._read(job.ROOT/f'run-{slot}.json')
    assert all(job.digest(k)==h for k,h in meta['pins'].items())
    data = [job._read(job.ROOT/f'{slot}-{k}.json.gz') for k,_,_ in roles]
    clips = [list(stream(slot,d)) for d in data]
    for i in range(job.CAP//2+30):
        img,draw = f.header('SO-101    /    Table tennis to first drop','SIMULATION     •     WRIST ONLY     /     1×')
        angle = np.rad2deg(job.old.ANGLES[slot])
        profile = job.PROFILES[slot]
        f.label(draw,20,77,f"Same release     •     Racket twist {angle:+.1f}°     •     Gravity {profile['gravity']:.2f}×     •     Racket mass {profile['paddle_mass']:.2f}×     •     No bounce practice",19,f.FOG)
        for k,(_,title,color) in enumerate(roles):
            x = 20+k*418
            d = data[k]
            view,eye = clips[k][min(i,len(clips[k])-1)]
            img.paste(view,(x,144))
            img.paste(eye,(x,430))
            f.label(draw,x,119,title,23,color,True)
            f.label(draw,x+238,461,'WRIST RGB',17,color,True)
            f.label(draw,x+238,490,'Agent view',17)
            f.label(draw,x+238,542,'Roll correction',17,f.FOG)
            f.label(draw,x+238,575,f"{-np.rad2deg(d['amount']) or 0.:+.1f}°",23,'white',True)
            count = job.j.s.base.consecutive([j for j,t in d['proof']['verified'] if t<=i/30+1.e-8])
            f.label(draw,x,632,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(clips[k]):
                t = d['trial']
                msg = f"Lost at {t['ticks']/60:.2f} s" if t['reason'] else 'Still active at 6 s'
                f.label(draw,x,672,msg+'    •    held',18,color,True)
        draw.rectangle((20,703,20+1239*min(1.,i*2/job.CAP),707),fill=f.MINT)
        yield img


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(job.ROOT/'transfer.mp4')],stdin=PIPE) as proc:
        for frame in render(2):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
