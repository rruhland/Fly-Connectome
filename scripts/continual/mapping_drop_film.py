"""CL197. Every release, including early losses, with public wrist RGB and spectator."""
from pathlib import Path
from subprocess import PIPE,Popen,run
import sys
from unittest.mock import patch
import numpy as np
from . import mapping_drop as study,table_drop_film as film
from .mapping_drop import ROOT,KEYS,CAP,CATALOGS,PROFILES,old,_read,_write,digest
from .table_drop_film import f

ROLES = [('zero','No correction',f.ORANGE),('one','After 1 table shot','#94caff'),
         ('six','After 11 table shots',f.MINT)]
MOVIE = ROOT/'first-drops.mp4'
LENGTH = CAP//2+30


def frames(row):
    idx = row['index']
    slot,physics = KEYS[idx%8]
    profiles = PROFILES[physics]
    catalog = CATALOGS[idx//8]
    records = [_read(ROOT/f'{idx}-{k}.json.gz') for k,_,_ in ROLES]
    assert all(r['amount']==row['trials'][r['method']]['angle'] for r in records)
    with (patch.object(old,'ANGLES',catalog.TOOLS),patch.object(film.job,'PROFILES',[profiles]*4),
          patch.object(old,'CAP',CAP)):
        clips = [list(film.stream(slot,r)) for r in records]
    panel = 'A' if idx<8 else 'B'
    for i in range(LENGTH):
        img,draw = f.header('SO-101    /    First drop after table tennis',
                            f'SIMULATION    •    1×    /    {idx+1:02} OF 16')
        info = (f"Set {panel}    •    Racket twist {np.rad2deg(row['twist']):+.1f}°    •    Gravity {profiles['gravity']:.3f}×"
                f"    •    Ball mass {profiles['mass']:.3f}×    •    Wrist camera only    •    No bounce practice")
        f.label(draw,20,77,info,19,f.FOG)
        for k,(role,title,color) in enumerate(ROLES):
            x = 20+418*k
            view,eye = clips[k][min(i,len(clips[k])-1)]
            img.paste(view,(x,144))
            img.paste(eye,(x,430))
            f.label(draw,x,119,title,23,color,True)
            f.label(draw,x+238,457,'WRIST RGB',17,color,True)
            f.label(draw,x+238,492,'Roll correction',17,f.FOG)
            f.label(draw,x+238,524,f"{-np.rad2deg(records[k]['amount']) or 0.:+.1f}°",23,'white',True)
            t = records[k]['trial']
            if t['score'] and i/30>=t['events'][2]['time']:
                f.label(draw,x+238,570,f"Drift {row['trials'][role]['drift']:.0f} mm",17,f.FOG)
            count = study.drop.j.s.base.consecutive([j for j,tick in records[k]['proof']['verified'] if tick<=i/30+1.e-8])
            f.label(draw,x,632,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(clips[k]):
                stop = f"Lost at {t['ticks']/60:.2f} s" if t['reason'] else 'Active at 2 s'
                f.label(draw,x,672,stop+'    •    held',18,color,True)
        draw.rectangle((20,703,20+1239*min(1.,i*2/CAP),707),fill=f.MINT)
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
    listing.write_text(''.join(f'file {k}.mp4\n' for k in range(16)))
    run(['ffmpeg','-v','error','-y','-f','concat','-i',str(listing),'-c','copy','-movflags','+faststart',
         str(MOVIE)],check=True)
    files = [MOVIE,ROOT/'results.json',Path(__file__),Path(film.__file__),Path(f.__file__)]
    _write(MOVIE.with_suffix('.json'),dict(frames=16*LENGTH,roles=[k for k,_,_ in ROLES],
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
