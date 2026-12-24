"""CL752. Render actual delivered sensor images. Simulation only, no controller inputs."""
from functools import lru_cache
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import finish_repeat as study
from .exposure_score import active

OUT=study.ROOT/'bounce-48.mp4'
BG='#101923'
MUTED='#b4c6d4'
INK='#f3f5f4'
GREEN='#74e6b2'
COLORS=('#72ceff','#fcac68','#c5afff')
WIDTH,HEIGHT=1280,800


@lru_cache(None)
def font(size,bold=False):
    path='/usr/share/fonts/truetype/dejavu/DejaVuSans'
    return ImageFont.truetype(path+('-Bold' if bold else '')+'.ttf',size)


def panel(frames,now,hits,trace,end,caption):
    screen=Image.new('RGB',(WIDTH,HEIGHT),BG)
    d=ImageDraw.Draw(screen)
    def label(x,y,s,sz=18,color=INK,bold=False,anchor='lm'):
        d.text((x,y),s,font=font(sz,bold),fill=color,anchor=anchor)
    label(32,37,'SO-101    /    Ball bouncing',26,INK,True)
    label(32,71,caption,16,MUTED)
    label(731,34,'Active hits',17,MUTED)
    label(731,70,'Speed > 50 mm/s and rise ≥ 45 mm',15,MUTED)
    label(880,31,str(sum(map(active,hits))),32,GREEN,True,'rm')
    label(1245,33,f'{now:+.2f} s' if now<0 else f'{now:.2f} s',24,INK,True,'rm')
    label(1245,70,{'edge':'Off edge','settled':'Settled'}.get(end,'Time from drop'),16,MUTED,False,'rm')
    for k,x,w,title in [(0,32,640,'Side camera'),(1,704,360,'Gripper camera')]:
        if k in frames:
            im=Image.fromarray(frames[k][...,::-1])
            if k:
                im=im.resize((360,480),Image.Resampling.LANCZOS)
            screen.paste(im,(x,106))
        label(x,609,title,17,INK,True)
    label(1092,130,'Last full rise',17,MUTED)
    complete=hits if end else hits[:-1]
    rise=f"{complete[-1]['rise']*100:.1f} cm" if complete else '—'
    label(1092,166,rise,24,GREEN,True)
    label(1092,210,'Target 16 cm',16,MUTED)
    label(1092,273,'Last impact',17,MUTED)
    label(1092,310,f"{hits[-1]['radius']*1000:.0f} mm" if hits else '—',24,INK,True)
    label(1092,352,'from center',16,MUTED)
    label(1092,383,'Rim at 76 mm',16,MUTED)
    label(1092,467,'Control',17,MUTED)
    label(1092,498,'30 Hz',22,INK,True)
    label(1092,552,'Camera marks',16,MUTED)
    label(1092,578,'+ encoders',16,MUTED)
    d.line((32,634,1248,634),fill='#344c60',width=1)
    label(32,660,'Joint motion',17,INK,True)
    for j,name in enumerate(('Shoulder','Elbow','Wrist flex')):
        label(32,694+29*j,name,16,COLORS[j])
    label(220,656,'+3°',15,MUTED)
    label(220,719,'0°',15,MUTED)
    label(220,780,'−3°',15,MUTED)
    label(1248,609,'Last 5 s',15,MUTED,False,'rm')
    for k in range(6):
        x=1247-196*k
        d.line((x,656,x,780),fill='#243645')
    for y in (656,718,780):
        d.line((268,y,1248,y),fill='#304859')
    for j,color in enumerate(COLORS):
        pts=[(round(1247-(now-t)*196),round(718-20*x[j+1])) for t,x in trace[-151:]]
        if len(pts)>1:
            d.line(pts,fill=color,width=2)
    return screen


def render(path=OUT):
    import cv2
    cv2.setNumThreads(1)
    old=study.old
    begin=next(r for r in study.pending() if r['seed']==75109 and r['role']=='center')
    row=study.base.join(begin,old.play.read(study.ROOT/'75109-center.json.gz'))
    render_record(row,path,'shaft_control',48,'SIMULATION     •     Rigid paddle     •     Release 75109')


def render_record(row,path,script,total,caption):
    old=study.old
    rig,sensor=old.prior.rig_for(row['mode'],row['flex'])
    world=old.play.desk.World(rig,row['seed'],'drop')
    world.flex.omega*=1.27 if row['swap'] else 1.
    model=old.play.desk.residual.fit(old.play.desk.residual.pairs()[:4],False)
    images=old.play.Images(rig,sensor,row['seed'],model)
    frames={}
    def grab(k,t,image):
        frames[k]=image.copy()
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',
         f'{WIDTH}x{HEIGHT}','-framerate','30','-i','-','-an','-c:v','libx264','-preset','fast',
         '-threads','2','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    history=[]
    marks=iter(row['detections'])
    with old.play.engine(script) as engine,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        step=old.prior.exchange(engine,row['sign'],row['swap'])
        for t in row['trace']:
            now=t['i']/30
            for mark,wrist in images.read(now,world.sample,grab):
                ref=next(marks)
                assert ref['gate']['stamp']==mark['stamp']
                for key,x in [('ball',mark['ball']),('face',mark['face']),('wrist',wrist)]:
                    assert ref[key]==json.loads(json.dumps(x))
            out=step(row['role'] if not history else None,t['obs'])
            steps=out.pop('steps')
            assert all(t[k]==v for k,v in out.items())
            history.append((now,out['measured']))
            if len(frames)==2:
                im=panel(frames,now,world.hits,history,world.end,caption)
                proc.stdin.write(im.tobytes())
            world.advance(t['i'],steps)
            if out['stopped']:
                break
        assert next(marks,None) is None and world.hits==row['contacts'] and world.end==row['end']
        assert sum(map(active,world.hits))==total
        proc.stdin.close()
        assert proc.wait()==0
    print(path)


if __name__=='__main__':
    render()
