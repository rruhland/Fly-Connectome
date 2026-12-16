"""CL372. Render all eight drops, verifying the recorded camera and motor history."""
from contextlib import closing
from pathlib import Path
from subprocess import PIPE,Popen,run
from unittest.mock import patch
import os
import sys
import numpy as np
from PIL import Image
from . import lesson_drop as job
from .lesson_drop import ROOT,table,w,_read,digest

MOVIE = ROOT/'first-drops.mp4'
COLUMNS = [('zero','No transfer','#ffb566'),('wrist','Learned wrist update','#69f3ce'),
           ('sign','Fixed size from angle sign','#94caff')]


def clip(slot,tape,settings):
    from scripts.experimental import so101_replay_films as f
    from scripts.experimental.so101_replay_capture import spectator
    mount = slot//2+1
    with patch.object(w.old,'ANGLES',table.ANGLES),w.old.scene(mount):
        a = w.world.WristWorld(view='wrist',physics=settings)
    with (closing(a),spectator(a.arena,True) as draw,patch.object(w.venue,'BALL_ORANGE',w.WHITE),
          patch.object(w.world,'_sight',w.detector.automatic)):
        rgb = a.rgb
        images,seq = [],[]
        def capture():
            raw = rgb()
            if not a.ticks%2:
                image,xy = draw()
                seq.append(dict(xy=xy))
                images.append((f.display(image,seq,len(seq)-1).resize((404,266)),
                               Image.fromarray(raw['wrist']).resize((224,168))))
            return raw
        with patch.object(a,'rgb',capture):
            a.reissue(tape)
        assert len(images)==(tape['ticks']+1)//2
        return images


def frames(slot,group,settings):
    from scripts.experimental import so101_replay_films as f
    d = group['donor']
    trials = {x['control']:x for x in group['trials']}
    views = [clip(slot,trials[k]['trial'],settings) for k,_,_ in COLUMNS]
    donor = 'legal return' if d['won'] else 'missed return'
    angle = np.rad2deg(table.ANGLES[slot//2+1])
    for i in range(90):
        img,p = f.header('SO-101    /    First drop after one table stroke',
                        f'SIMULATION    •    1×    /    {slot*2+int(d["won"])+1} OF 8')
        f.label(p,20,79,f'Table outcome   {donor}      •      Racket rotation   {angle:+.1f}°      •      Physics   {"AB"[slot%2]}      •      Wrist camera only',20,f.FOG)
        for j,(role,title,color) in enumerate(COLUMNS):
            x = 20+418*j
            pos = min(i,len(views[j])-1)
            view,eye = views[j][pos]
            img.paste(view,(x,144))
            img.paste(eye,(x,430))
            f.label(p,x,119,title,22,color,True)
            f.label(p,x+238,455,'WRIST RGB',16,color,True)
            t = trials[role]['trial']
            paid = [e for e in t['events'] if e['kind']=='bounce' and e['time']<=i/30.+1.e-8]
            if paid:
                hit = next(e for e in t['events'] if e['kind']=='contact')
                drift = 1000*np.linalg.norm(np.subtract(paid[0]['ball'][:2],hit['ball'][:2]))
                f.label(p,x+238,503,'First drift',17,f.FOG)
                f.label(p,x+238,538,f'{drift:.1f} mm',24,'white',True)
            count = sum(when<=i/30.+1.e-8 for _,when in trials[role]['proof']['verified'])
            f.label(p,x,631,f"{count} verified flight{'s' if count!=1 else ''}",23,'white',True)
            if i>=len(views[j]):
                stop = f"Lost at {t['ticks']/60:.2f} s" if t['reason'] else 'Active at 2 s'
                f.label(p,x,671,stop+'    •    held',18,color,True)
        p.rectangle((20,703,20+1239*min(1.,i/60),707),fill=f.MINT)
        yield img


def encode(folder,slot):
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    d = _read(ROOT/f'case-{slot}.json.gz')
    assert all(digest(f)==h for f,h in d['pins'].items())
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p',str(folder/f'{slot}.mp4')],stdin=PIPE) as proc:
        for group in d['rows']:
            for frame in frames(slot,group,d['settings']):
                proc.stdin.write(frame.tobytes())
            print(slot,group['donor']['id'],flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoding failed')


def join(folder):
    listing = folder/'list.txt'
    listing.write_text(''.join(f'file {k}.mp4\n' for k in range(4)))
    run(['ffmpeg','-v','error','-y','-f','concat','-i',str(listing),'-c','copy','-movflags','+faststart',
         str(MOVIE)],check=True)


if __name__=='__main__':
    folder = Path(os.environ['CL372_FRAMES'])
    if sys.argv[1]=='join':
        join(folder)
    else:
        encode(folder,int(sys.argv[1]))
