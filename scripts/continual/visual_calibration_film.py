"""CL141. Spectator and true wrist RGB from the same four new first drops."""
from pathlib import Path
from subprocess import PIPE,Popen
import sys
from unittest.mock import patch
import numpy as np
from . import visual_calibration as run, table_drop_film as film

f = film.f
ROLES = [('zero','No table correction',f.ORANGE),('signed','Direction only','#94caff'),
         ('carry','Learned angle',f.MINT)]


def frames(slot):
    meta = run._read(run.ROOT/f'run-{slot}.json')
    assert all(run.digest(k)==h for k,h in meta['pins'].items())
    data = [run._read(run.ROOT/f'{slot}-{k}.json.gz') for k,_,_ in ROLES]
    models,last,_,_ = run.train(set())
    with np.load(run.ROOT/f'first-{slot}.npz') as v:
        options = run.choose(v['rgb'],models,last)
    assert all(d['amount']==options[d['method']] for d in data)
    with patch.object(run.old,'ANGLES',run.TOOLS),patch.object(film.job,'PROFILES',run.PHYSICS*2):
        clips = [list(film.stream(slot,d)) for d in data]
    profile = run.PHYSICS[slot%2]
    for i in range(run.CAP//2+30):
        img,draw = f.header('SO-101    /    First drop after table tennis',
                            f'SIMULATION    •    1×    /    {slot+1} OF 4')
        f.label(draw,20,77,f"Same release     •     Racket twist {np.rad2deg(run.TOOLS[slot]):+.1f}°     •     Gravity {profile['gravity']:.2f}×     •     Racket mass {profile['paddle_mass']:.2f}×     •     No bounce practice",19,f.FOG)
        for k,(_,title,color) in enumerate(ROLES):
            x = 20+k*418
            d = data[k]
            view,eye = clips[k][min(i,len(clips[k])-1)]
            img.paste(view,(x,144))
            img.paste(eye,(x,430))
            f.label(draw,x,119,title,23,color,True)
            f.label(draw,x+238,461,'WRIST RGB',17,color,True)
            f.label(draw,x+238,490,'Only camera',17)
            f.label(draw,x+238,542,'Roll correction',17,f.FOG)
            f.label(draw,x+238,575,f"{-np.rad2deg(d['amount']) or 0.:+.1f}°",23,'white',True)
            count = run.drop.j.s.base.consecutive([j for j,t in d['proof']['verified'] if t<=i/30+1.e-8])
            f.label(draw,x,632,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(clips[k]):
                t = d['trial']
                msg = f"Lost at {t['ticks']/60:.2f} s" if t['reason'] else 'Still active at 4 s'
                f.label(draw,x,672,msg+'    •    held',18,color,True)
        draw.rectangle((20,703,20+1239*min(1.,i*2/run.CAP),707),fill=f.MINT)
        yield img


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    path = run.ROOT/'first-drops.mp4'
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=PIPE) as proc:
        for k in range(4):
            for frame in frames(k):
                proc.stdin.write(frame.tobytes())
            print(k,flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    files = [path,Path(__file__),Path(film.__file__),Path(f.__file__),*[run.ROOT/f'run-{i}.json' for i in range(4)]]
    run._write(path.with_suffix('.json'),dict(frames=600,roles=[k for k,_,_ in ROLES],
        pins={str(v.resolve().relative_to(Path.cwd())):run.digest(v) for v in files}))
