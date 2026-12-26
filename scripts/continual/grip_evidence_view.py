"""CL1621. Plot the recorded patch pairs with fixed and moving match scores."""
from base64 import b64encode
import gzip
import json

import cv2

from . import grip_evidence_play as play, grip_evidence as test, grip_evidence_score as score


def render():
    data = json.loads(gzip.decompress((play.ROOT/'results.json.gz').read_bytes()))
    rows = [p['rows'][-1] for p in data['panels'] if p['clock']=='locked']
    width,height = 1190,178+len(rows)*206
    ink,sub,blue,gold = '#172d3e','#43566a','#0677a5','#bb5119'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<title>Template correlation during four simulated held descents</title>',
           '<rect width="100%" height="100%" fill="#f7f9fb"/>']
    def label(x,y,value,size=16,color=ink,bold=False):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans,sans-serif" '
                   f'font-size="{size}" font-weight="{700 if bold else 400}">{value}</text>')

    label(24,40,'Where the fingers moved',28,bold=True)
    label(24,70,'CL1621  /  Held descents, locked clock. All four balls moved with the fingers. Each image spans 73 × 89 pixels.',16,sub)
    label(24,101,'Blue outlines show the original grip windows.',16,blue,True)
    label(462,101,'Orange outlines show the additional lower strips.',16,gold,True)
    for x,t in ((24,'Offer'),(163,'Before'),(329,'Before'),(495,'At cue'),(661,'Without hand'),(837,'Lower strip correlations')):
        label(x,139,t,16,bold=True)
    for i,r in enumerate(rows):
        y = 153+i*206
        raw = r['probes']['raw']
        label(24,y+32,str(r['seed']),19,bold=True)
        label(24,y+62,f"{r['observation']['down']:.2f} radii",15,sub)
        label(24,y+115,'Added veto',15,sub)
        label(24,y+143,'Yes' if raw['veto'] else 'No',20,bold=True)
        for x,variant,when,tiles,color in ((163,'raw','before',test.ORIGINAL,blue),
                (329,'raw','before',test.LOWER,gold),(495,'raw','after',(),gold),
                (661,'no_hand','after',(),gold)):
            pixels,_ = play.decoded(r['probes'][variant][when])
            ok,png = cv2.imencode('.png',pixels)
            assert ok
            src = b64encode(png.tobytes()).decode('ascii')
            out.append(f'<image x="{x}" y="{y}" width="146" height="178" '
                       f'xlink:href="data:image/png;base64,{src}"/>')
            for left,right,top,end in tiles:
                out.append(f'<rect x="{x+2*left}" y="{y+2*top}" width="{2*(right-left)}" '
                           f'height="{2*(end-top)}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x,t in ((835,'Side'),(914,'Fixed'),(1000,'Moving'),(1102,'Gain')):
            label(x,y+25,t,15,sub,True)
        for j,match in enumerate(raw['lower']):
            yy=y+56+j*27
            label(835,yy,['Left','Right'][j])
            if 'missing' in match:
                label(914,yy,'Outside crop',16,sub)
            else:
                a,b=match['fixed'],match['moving']
                for x,val in ((914,f'{a:.3f}'),(1000,f'{b:.3f}'),(1102,f'{b-a:+.3f}')):
                    label(x,yy,val)
        for yy,name,tiles in ((120,'Original sides',test.ORIGINAL[1:]),(148,'Lower sides',test.LOWER)):
            level = score.movement(r,'no_hand',tiles)
            label(835,y+yy,name,15,sub)
            label(978,y+yy,f'{level:.2f} gray levels',15,bold=True)
        out.append(f'<path d="M24 {y+192} H1166" stroke="#cbd4dd"/>')
    return '\n'.join(out+['</svg>',''])


if __name__=='__main__':
    target = play.ROOT/'evidence.svg'
    if target.exists():
        assert render()==target.read_text()
    else:
        with target.open('x') as f:
            f.write(render())
