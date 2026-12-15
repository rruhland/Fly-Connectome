"""CL167. All six failed table openings, including a missing observation."""
from pathlib import Path
from subprocess import PIPE,Popen
import sys
from unittest.mock import patch
import numpy as np
from . import single_drop as run, table_drop_film as film

f = film.f
ROLES = [('zero','No table correction',f.ORANGE),('write','One table fault',f.MINT),
         ('vision','Prior visual fit','#94caff')]


def frames(index,slot,row):
    meta = run._read(run.ROOT/f'run-{slot//4}.json')
    assert all(run.digest(k)==h for k,h in meta['pins'].items())
    data = [run._read(run.ROOT/f'{slot}-{k}.json.gz') for k,_,_ in ROLES]
    assert not row['legal']
    assert all(d['amount']==row['trials'][d['method']]['angle'] for d in data)
    profile = run.PROFILES[slot%2]
    with patch.object(run.old,'ANGLES',run.TOOLS),patch.object(film.job,'PROFILES',[profile]*4):
        clips = [list(film.stream(slot//4,d)) for d in data]
    signal = 'No fifth packet' if row['angles'][1] is None else 'Impulse measured'
    for i in range(run.CAP//2+30):
        img,draw = f.header('SO-101    /    First drop after a failed return',
                            f'SIMULATION    •    1×    /    {index+1} OF 6')
        f.label(draw,20,77,f"Shot {row['launch']}    •    {signal}    •    Twist {np.rad2deg(run.TOOLS[slot//4]):+.1f}°     •     Gravity {profile['gravity']:.2f}×     •     Racket mass {profile['paddle_mass']:.2f}×     •     No bounce practice",19,f.FOG)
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
                msg = f"Lost at {t['ticks']/60:.2f} s" if t['reason'] else 'Active at 2 s'
                f.label(draw,x,672,msg+'    •    held',18,color,True)
        draw.rectangle((20,703,20+1239*min(1.,i*2/run.CAP),707),fill=f.MINT)
        yield img


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    path = run.ROOT/'after-faults.mp4'
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=PIPE) as proc:
        rows = run._read(run.ROOT/'results.json')['rows']
        cases = [i for i,r in enumerate(rows) if not r['legal']]
        assert len(cases)==6
        for k,j in enumerate(cases):
            for frame in frames(k,j,rows[j]):
                proc.stdin.write(frame.tobytes())
            print(k,flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    files = [path,run.ROOT/'results.json',Path(__file__),Path(film.__file__),Path(f.__file__),*[run.ROOT/f'run-{i}.json' for i in range(4)]]
    run._write(path.with_suffix('.json'),dict(frames=540,cases=cases,roles=[k for k,_,_ in ROLES],
        pins={str(v.resolve().relative_to(Path.cwd())):run.digest(v) for v in files}))
