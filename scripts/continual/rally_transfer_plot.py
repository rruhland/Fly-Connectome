"""CL1687. One mark per native test, with gaps between different sample heights."""
import json
from .rally_transfer_heights import OUT, ROOT

NAMES = ['Ordinary', 'Learned rank 1', 'Learned rank 2', 'Sibling, ordinary',
         'Ordinary', 'Command rank 2', 'Sibling, ordinary']
INK, WIN, LOSS, NONE = '#162d43', '#006f65', '#cf532e', '#d3dde3'


def plot(data):
    assert [p['um'] for p in data] == list(range(-1000,1001,50))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 480">',
             '<title>Legal replies under incoming height changes on two selected branches</title>',
             '<rect width="960" height="480" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    def label(x,y,s,size=15,bold=False,anchor='start'):
        weight = 'bold' if bold else 'normal'
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{INK}" text-anchor="{anchor}">{s}</text>')
    def tile(x,y,color):
        parts.append(f'<rect x="{x-7}" y="{y-10}" width="14" height="20" rx="2" fill="{color}"/>')
    label(20,33,'A return at three heights can fail between them',23,True)
    label(20,61,'Incoming height change at the second cue, mm',15)
    for x,color,text in ((568,WIN,'Legal'),(669,LOSS,'Contact fault'),(839,NONE,'Miss')):
        tile(x,56,color)
        label(x+14,61,text)
    for x,s in zip((202,362,522,682,842),('−1.0','−0.5','0','+0.5','+1.0'),strict=True):
        label(x,101,s,14,True,'middle')
    label(913,101,'Legal',14,True,'middle')
    for y,s in ((132,'11882   ·   −0.5 rad pan'),(313,'10669   ·   +0.5 rad pan')):
        label(20,y,s,16,True)
    for i,(s,y) in enumerate(zip(NAMES,(159,191,223,255,340,372,404),strict=True)):
        label(20,y+5,s)
        wins = 0
        for j,row in enumerate(data):
            t = row['trials'][i]
            wins += int(t['legal'])
            tile(202+j*16,y,WIN if t['legal'] else LOSS if t['hit'] else NONE)
        label(913,y+5,f'{wins}/41',15,True,'middle')
    for x in (202,522,842):
        for y,h in ((145,124),(326,92)):
            parts.append(f'<rect x="{x-9}" y="{y}" width="18" height="{h}" rx="3" '
                         f'fill="none" stroke="{INK}" stroke-width="1.5"/>')
    label(20,456,'Outlines mark the initial three heights. Each square is one native test at 0.05 mm spacing.',14)
    return '\n'.join(parts+['</g></svg>',''])


if __name__=='__main__':
    with (ROOT/'heights.svg').open('x') as stream:
        stream.write(plot(json.loads(OUT.read_bytes())['rows']))
