"""Compose verified captures. Graphics are added after the native runs."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from subprocess import PIPE, Popen
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path('artifacts/so101_replays')
INK, DUSK, MINT, ORANGE, FOG = '#0b1826', '#142b3c', '#69f3ce', '#ffb566', '#b9cddc'
CLIPS = dict(standard=['standard'], hybrid=['hybrid'], rapid=['rapid3','rapid6','rapid1'],
             wrist=['wrist','AM-table'], transfer=['last-game','first-drop'],
             adaptation=['AM-table','AM-frozen','AP-table','AP-frozen'])
TITLES = {
    'last-game': ('05   /   Table tennis     1 of 2', 'Final game of six. The same player takes its table memory into the first drop.'),
    'first-drop': ('05   /   First drop     2 of 2', '56 prior table returns. Zero prior bounce trials. A heavier ball, changed motors and gusts.'),
    'standard': ('01   /   Sustained rally', 'Opening 16 seconds of the verified 340-return rally. The serve earns zero.'),
    'hybrid': ('02   /   External + wrist', 'The left camera stays fixed. The right camera moves with the gripper.'),
    'rapid3': ('03   /   Rapid changes     1 of 3', 'Watch the side switch. The last reply speeds up from 2.79 to 5.09 m/s.'),
    'rapid6': ('03   /   Rapid changes     2 of 3', 'The arm returns a low drive, then misses a short ball angled across the table.'),
    'rapid1': ('03   /   Rapid changes     3 of 3', 'Deep bounce. The arm touches the ball but fails to return it legally.'),
    'wrist': ('04   /   Wrist only     •     Table tennis', 'Three legal returns. The next clip is a separate first-drop test with the same mount.'),
    'AM-table': ('04   /   Wrist only     •     First drop', 'Same mount. New dynamics. The controller starts with zero bounce updates.'),
}
LABELS = {'left':'EXTERNAL   /   LEFT', 'right':'EXTERNAL   /   RIGHT', 'wrist':'WRIST CAMERA'}
FPS = 30


@lru_cache(None)
def font(size, bold):
    face = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/truetype/open-sans/OpenSans-{face}.ttf', size)


def label(draw, x, y, s, size=20, color='white', bold=False, anchor='lm'):
    draw.text((x,y), s, font=font(size,bold), fill=color, anchor=anchor)


def header(title, info):
    img = Image.new('RGB', (1280,720), INK)
    draw = ImageDraw.Draw(img)
    draw.rectangle((20,19,25,52),fill=MINT)
    label(draw, 42,33,title,29,'white',True)
    label(draw,1258,33,info,19,FOG,True,'rm')
    return img, draw


def read_capture(root, key):
    d = json.loads((root/key/'capture.json').read_text())
    assert sha256(Path(d['source']).read_bytes()).hexdigest() == d['sha256']
    assert [r['t'] for r in d['frames']] == list(range(0,d['commands'],2))
    return d


def display(view, seq, i):
    im = Image.fromarray(view)
    pen = ImageDraw.Draw(im,'RGBA')
    for back in range(min(5,i),0,-1):
        x,y = seq[i-back]['xy']
        radius = 4 if back<=2 else 3
        pen.ellipse((x-radius,y-radius,x+radius,y+radius), fill=(255,195,92,215-33*back))
    x,y = seq[i]['xy']
    pen.ellipse((x-11,y-11,x+11,y+11),outline=(255,252,220,220),width=2)
    return im


def panel(img, draw, views, name, y):
    img.paste(Image.fromarray(views[name]).resize((368,276)),(892,y))
    draw.rectangle((892,y,1115,y+31),fill=INK)
    label(draw,904,y+15,LABELS[name],15,MINT,True)


def single(root, key, d):
    seq = d['frames']
    title, foot = TITLES[key]
    for i,row in enumerate(seq):
        img,draw = header(title,'SO-101    /    NATIVE SIMULATION     •     1×')
        with np.load(root/key/f"{row['t']:04}.npz") as data:
            img.paste(display(data['view'],seq,i),(20,72))
            names = [n for n in data.files if n != 'view']
            panel(img,draw,data,names[0],72)
            if len(names) == 2:
                panel(img,draw,data,names[1],364)
            else:
                draw.rectangle((892,364,1259,639),fill=DUSK)
                if key=='wrist':
                    items = [('Active camera','Wrist only'), ('Field of view','134°'),
                             ('Joint control','60 Hz'), ('Image rate','30 Hz')]
                else:
                    items = [('Height updates',str(row['trials'])), ('Gravity estimate',f"{row['g']:.2f} m/s²"),
                             ('Rebound estimate',f"{row['e']:.3f}"), ('Target rise','120 mm')]
                for j,(name,value) in enumerate(items):
                    y = 403+65*j
                    label(draw,910,y,name,19,FOG)
                    label(draw,1240,y,value,21,MINT,True,'rm')
        noun = 'FLIGHTS' if 'trials' in row else 'RETURNS'
        draw.rounded_rectangle((34,86,230,128),radius=6,fill=INK)
        label(draw,47,106,f"{row['count']:02}   {noun}",21,MINT,True)
        label(draw,22,676,foot,21)
        label(draw,1258,676,f"{i/FPS:.1f} s",21,FOG,True,'rm')
        draw.rectangle((20,706,20+1239*(i+1)/len(seq),709), fill=MINT)
        yield img


def compare(root, profile, captures):
    a,b = [captures[f'{profile}-{r}']['frames'] for r in ('table','frozen')]
    assert a[0]['trials']==b[0]['trials']==0
    for i in range(len(a)):
        img,draw = header('06   /   First drop under changed physics',f'SO-101    /    SIMULATION     •     {profile}     •     1×')
        for j,(role,title,seq,color) in enumerate((('table','Online updates',a,MINT),('frozen','Updates frozen',b,ORANGE))):
            left = 20 + 628*j
            idx = min(i,len(seq)-1)
            row = seq[idx]
            with np.load(root/f'{profile}-{role}'/f"{row['t']:04}.npz") as data:
                image = display(data['view'],seq,idx).resize((612,402))
            img.paste(image,(left,129))
            label(draw,left,98,title,25,color,True)
            label(draw,left+612,98,f"{row['count']:02} flights",24,'white',True,'rm')
            if i>=len(seq):
                draw.rectangle((left,471,left+611,530),fill=DUSK)
                label(draw,left+306,500,f"Ball dropped at {len(seq)/FPS:.1f} s   •   frame held",21,color,True,'mm')
            label(draw,left,567,f"Height updates   {row['trials']}     /     Rebound estimate   {row['e']:.3f}",20,FOG)
        draw.line((20,608,1260,608),fill=DUSK,width=2)
        label(draw,20,640,'Identical release and table-derived motor timing. Both controllers react to wrist images.',21)
        label(draw,20,675,'Only the left one updates tilt, gravity and rebound during the drop.',20,FOG)
        label(draw,1258,675,f'{i/FPS:.1f} s',20,MINT,True,'rm')
        draw.rectangle((20,706,20+1239*(i+1)/len(a),709),fill=MINT)
        yield img


def encode(root,name):
    captures = {k:read_capture(root,k) for k in CLIPS[name]}
    if name == 'transfer':
        assert captures['last-game']['shared_checkpoint'] == captures['first-drop']['shared_checkpoint']
    output = OUT/f'{name}.mp4'
    parts = ['AM','AP'] if name=='adaptation' else CLIPS[name]
    frames = 0
    with Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                '-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(output)], stdin=PIPE) as proc:
        for key in parts:
            stream = compare(root,key,captures) if name=='adaptation' else single(root,key,captures[key])
            for image in stream:
                proc.stdin.write(image.tobytes())
                frames += 1
            for _ in range(24):
                proc.stdin.write(image.tobytes())
                frames += 1
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    for d in captures.values():
        d['count'] = d.pop('frames')[-1]['count']
    receipt = dict(sha256=sha256(output.read_bytes()).hexdigest(),fps=FPS,frames=frames,captures=captures)
    output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(name,frames,flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for key in sys.argv[2:] or CLIPS:
        encode(Path(sys.argv[1]),key)
