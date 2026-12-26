"""Draw CL1642's two-controller trace from committed measurements."""
from html import escape
from pathlib import Path
import gzip
import json

ROOT = Path('artifacts/cl1642_flicker_play')
STEP = 360/4096
DARK,BLUE,RED,GREY = '#172b40','#006d78','#bf4328','#536880'


def make():
    tracks = {}
    for key in ('cap','paired'):
        trials = json.loads(gzip.decompress((ROOT/f'{key}-3.json.gz').read_bytes()))
        r, = [v for v in trials if v['seed']==164231]
        tracks[key] = {t['i']:t for t in r['trace']}
    check, = [r for r in json.loads((ROOT/'check-3.json').read_bytes())['rows'] if r['seed']==164231]
    assert check['difference']==9
    assert all(tr[10]['stopped'] and not tr[9]['stopped'] for tr in tracks.values())
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="636" viewBox="0 0 1060 636">',
           '<title>Wrist pitch and image loss on simulated drop 164231</title>',
           '<rect width="1060" height="636" fill="#ffffff"/>']
    add = out.append
    def label(x,y,s,size=16,color=DARK,align='start',weight=400):
        add(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" font-size="{size}" '
            f'font-weight="{weight}" font-family="DejaVu Sans,sans-serif">{escape(s)}</text>')
    def line(x,y,a,b,color,width=1):
        add(f'<path d="M{x} {y}L{a} {b}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    def X(t):
        return 110+55*(t-4)
    label(42,38,'CL1642   /   SIMULATED DROP 164231     •     30 Hz JOINT CONTROL',15,BLUE,weight=700)
    label(42,79,'One visible frame between two missed detections',31,weight=700)
    label(42,111,'Both cameras see the ball at 300 ms. At 333 ms the motion estimate expires and both arms hold.',17,GREY)
    add(f'<rect x="{X(10)}" y="137" width="{X(20)-X(10)}" height="326" fill="#f1f5f8"/>')
    for j in (0,8,16,24,32):
        y = 463-10*j
        line(X(4),y,X(20),y,'#dce5eb')
        label(91,y+5,str(j),15,GREY,'end')
    label(42,303,'Counts',14,GREY,'middle')
    line(X(9),137,X(9),463,'#cb9139',2)
    line(X(10),137,X(10),463,DARK,2)
    label(X(10)+13,164,'Hold begins',16,weight=700)
    for j in range(4,21):
        t = tracks['paired'][j]
        if j<=10:
            state = 'OK' if any(t['obs']['samples']) else 'Pair' if t['obs']['pairNow'] else 'Gap'
            label(X(j),492,state,14,{'OK':BLUE,'Pair':'#985a05','Gap':RED}[state],'middle',700)
        if j in (4,6,8,9,10,12,14,16,18,20):
            label(X(j),519,str(round(1000*j/30)),15,GREY,'middle')
    label(39,492,'Vision',14,GREY)
    label(39,519,'ms',14,GREY)
    label(492,493,'No further action after expiry',15,GREY)
    for k,color in [('paired',RED),('cap',BLUE)]:
        tr = tracks[k]
        for kind in ['issued','measured']:
            points = [(X(j),round(463-10*tr[j][kind][3]/STEP,2)) for j in range(4,21)]
            if kind=='issued':
                path = f'M{points[0][0]} {points[0][1]}'+''.join(f'H{x}V{y}' for x,y in points[1:])
                add(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.2" stroke-dasharray="7 6"/>')
            else:
                path = 'M'+'L'.join(f'{x} {y}' for x,y in points)
                add(f'<path d="{path}" stroke="{color}" stroke-width="3.7" fill="none"/>')
                for x,y in points[5:]:
                    add(f'<circle cx="{x}" cy="{y}" r="3.3" fill="{color}"/>')
    for x,k,name,c in [(42,'cap','Capped brake',BLUE),(546,'paired','Paired position',RED)]:
        a = check[k]['end']
        label(x,566,f"{name}   ·   {a['pitch']} counts   ·   {a['travel']:.2f}° travel",19,c,weight=700)
    label(42,600,'Solid lines show wrist pitch. Dashed lines show the command. One count is 0.088°.',15,GREY)
    label(42,623,'Travel sums all five joints over the next 500 ms. The graph shows the first 333 ms after the hold.',15,GREY)
    return '\n'.join([*out,'</svg>',''])


if __name__=='__main__':
    with (ROOT/'wrist.svg').open('x') as f:
        f.write(make())
