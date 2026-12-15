"""CL163. Render the verified 13-return example, including the final arm fault."""
from contextlib import closing
from bisect import bisect_right
from pathlib import Path
from subprocess import Popen,PIPE
import sys
from unittest.mock import patch
import numpy as np
from .pan_deck import Deck,_read,_write,digest,ROOT
from . import live_stand


def run():
    import mujoco as mj
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import so101_replay_films as film,so101_replay_capture as capture
    from PIL import Image
    panel = Deck(0).root
    path = panel/'case-2/pan/direct/fixed-01.json.gz'
    stamp = panel/'results.json'
    summary = _read(stamp)
    assert digest(path)==summary['pins'][str(path)]
    p, = _read(path)['points']
    decisions = [r for r in summary['checks']['prepared']['decisions'] if r['launch']==4960]
    assert p['card']['id']==4960 and p['closing_count']==13 and len(decisions)==len(p['windows'])
    starts = [v['t'] for v in p['windows']]
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    target = ROOT/'rally-4960.mp4'
    temp = target.with_suffix('.tmp.mp4')
    args = ['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
            '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
            '-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    with (live_stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([]),
          capture.spectator(a,False) as draw,closing(mj.Renderer(a.model,height=276,width=368)) as close,
          Popen(args,stdin=PIPE) as proc):
        a.max_steps = 1000000
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.lookat[:] = [0.,-1.55,1.025]
        camera.distance,camera.azimuth,camera.elevation = 1.17,-54.,-11.
        step = 0
        orig = a.exchange
        seq = []
        def tap(*args,**kwargs):
            nonlocal step
            if not step%2:
                view,xy = draw()
                seq.append(dict(xy=xy))
                close.update_scene(a.data,camera=camera)
                close.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                close.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                image,d = film.header('SO-101    /    A 13-return rally','NATIVE SIMULATION    •    1×     /     LAUNCH 4960')
                image.paste(film.display(view,seq,len(seq)-1),(20,72))
                image.paste(Image.fromarray(close.render()),(892,72))
                n = bisect_right(p['counted_times'],a.data.time+1.e-8)
                k = bisect_right(starts,step)-1
                role = decisions[k]['stroke'] if k>=0 else 0
                title = ('Standard stroke','High arc','Wide sweep')[role] if k>=0 else 'Waiting for serve'
                film.label(d,910,393,'LEGAL RETURNS',18,film.FOG,True)
                film.label(d,910,463,str(n),70,film.MINT,True)
                film.label(d,910,547,'LATEST STROKE',17,film.FOG,True)
                film.label(d,910,599,title,29,film.ORANGE if role==2 else 'white',True)
                footer = 'The wide sweep on return four changed the rest of the rally.'
                if k<3:
                    footer = 'The arm uses two external cameras. Both views here are for spectators.'
                if step==len(p['actions'])-1:
                    footer = 'The arm missed the next return. The streak ended at 13.'
                film.label(d,20,672,footer,20,film.FOG)
                film.label(d,1260,672,f'{step/60:.1f} s',19,film.FOG,True,'rm')
                d.rectangle((20,705,20+1240*(step+1)/len(p['actions']),709),fill=film.MINT)
                proc.stdin.write(image.tobytes())
                if step==len(p['actions'])-1:
                    for _ in range(30):
                        proc.stdin.write(image.tobytes())
                if step%300==0:
                    print(step,n,flush=True)
            step += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            proof = w.replay(a,p,0)
        assert step==len(p['actions']) and proof['count']['closing']==13
    assert proc.returncode==0
    temp.replace(target)
    files = [path,stamp,target,Path(__file__),Path(w.__file__),Path(film.__file__),Path(capture.__file__)]
    _write(ROOT/'film.json',dict(proof=proof,frames=len(seq)+30,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    run()
