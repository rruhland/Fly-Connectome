"""CL267. Re-render the full white-ball roster and check the public sighting stream."""
from pathlib import Path
from subprocess import PIPE,Popen,run
import sys
from unittest.mock import patch
import numpy as np
from . import color_drop as study,table_drop_film as film
from .color_drop import ROOT,IDS,old,job,world,venue,WHITE,_read,_write,digest
from .table_drop_film import f

ROLES = [('zero','No correction',f.ORANGE),('six','After 11 table shots',f.MINT),
         ('gap','Same memory + 100 ms gap','#94caff')]
MOVIE = ROOT/'white-ball.mp4'
LENGTH = 90


def clip(idx,d):
    panel,_,slot,profile = study.setup(idx)
    sensor = study.Sensor(d['method'])
    with (patch.object(old,'ANGLES',job.CATALOGS[panel].TOOLS),patch.object(old,'CAP',job.CAP),
          patch.object(film.job,'PROFILES',[profile]*4),patch.object(venue,'BALL_ORANGE',WHITE),
          patch.object(world,'_sight',sensor)):
        images = list(film.stream(slot,d))
    assert sensor.raw==d['raw'] and sensor.start==d['gap']
    return images


def frames(row):
    idx = row['index']
    records = [_read(ROOT/f'{idx}-{k}.json.gz') for k,_,_ in ROLES]
    clips = [clip(idx,r) for r in records]
    for i in range(LENGTH):
        img,draw = f.header('SO-101    /    First drop after table tennis',
                            f'SIMULATION    •    1×    /    {IDS.index(idx)+1} OF 8')
        f.label(draw,20,77,f"White ball    •    Gripper camera only    •    No bounce practice    •    Racket twist {np.rad2deg(row['twist']):+.1f}°    •    Dynamics {1+row['profile']}",19,f.FOG)
        for k,(role,title,color) in enumerate(ROLES):
            x = 20+418*k
            d = records[k]
            view,eye = clips[k][min(i,len(clips[k])-1)]
            img.paste(view,(x,144))
            img.paste(eye,(x,430))
            f.label(draw,x,119,title,22,color,True)
            gap = d['gap']
            if gap is not None and gap<=2*i<gap+6:
                draw.rectangle((x,430,x+223,597),fill=f.DUSK)
                f.label(draw,x+112,512,'Input withheld',19,color,True,'mm')
            f.label(draw,x+238,455,'WRIST RGB',17,color,True)
            t = d['trial']
            if t['score'] and i/30>=t['events'][2]['time']:
                f.label(draw,x+238,501,'First drift',17,f.FOG)
                f.label(draw,x+238,537,f"{row['trials'][role]['drift']:.0f} mm",25,'white',True)
            count = study.drop.j.s.base.consecutive([j for j,tick in d['proof']['verified'] if tick<=i/30+1.e-8])
            f.label(draw,x,632,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(clips[k]):
                stop = f"Lost at {t['ticks']/60:.2f} s" if t['reason'] else 'Active at 2 s'
                f.label(draw,x,672,stop+'    •    held',18,color,True)
        draw.rectangle((20,703,20+1239*min(1.,i/60),707),fill=f.MINT)
        yield img
def encode(folder,slot):
    rows = _read(ROOT/'results.json')['rows']
    for row in rows[slot::4]:
        idx = row['index']
        with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                    '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                    '-threads','1','-pix_fmt','yuv420p',str(folder/f'{idx}.mp4')],stdin=PIPE) as proc:
            for frame in frames(row):
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('encoding failed')
        print(idx,flush=True)


def merge(folder):
    listing = folder/'list.txt'
    listing.write_text(''.join(f'file {k}.mp4\n' for k in IDS))
    run(['ffmpeg','-v','error','-y','-f','concat','-i',str(listing),'-c','copy','-movflags','+faststart',
         str(MOVIE)],check=True)
    files = [MOVIE,ROOT/'results.json',Path(__file__),Path(film.__file__),Path(f.__file__),Path(study.__file__)]
    _write(MOVIE.with_suffix('.json'),dict(frames=len(IDS)*LENGTH,roles=[k for k,_,_ in ROLES],
           pins={str(v.resolve().relative_to(Path.cwd())):digest(v) for v in files}))


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    assert all(digest(k)==v for k,v in _read(ROOT/'results.json')['pins'].items())
    if len(sys.argv)>2:
        encode(folder,int(sys.argv[2]))
    else:
        merge(folder)
