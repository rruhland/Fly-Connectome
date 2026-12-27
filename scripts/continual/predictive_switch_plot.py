"""CL1711. Final memory commitments and the evidence accumulated at each switch."""
import json
from .predictive_switch_score import OUT,ROOT

SVG = ROOT/'retrieval.svg'
INK,GRAY = '#172d45','#687b8e'
COLORS = ('#986511','#14797a','#76519e')


def figure(report):
    blocks = report['blocks']
    assert len(blocks)==8 and all(len(v['counts'])==1 for v in blocks)
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 496">',
             '<title>Three unlabeled memories and the delay in retrieving each after a task change</title>',
             '<rect width="900" height="496" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    def label(x,y,s,sz=14,bold=False,anchor='start',c=INK):
        w = 'bold' if bold else 'normal'
        lines.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" font-weight="{w}" '
                     f'text-anchor="{anchor}">{s}</text>')
    label(22,33,'The observer reused three memories across eight blocks',23,True)
    label(22,60,'Each column represents one block. The task and block number were hidden from the observer.')
    titles = ('Movements','Final memory','After 1 read','After 2 reads','After 3 reads','After 5 reads')
    for y,title in zip((133,173,258,298,338,378),titles,strict=True):
        label(24,y,title,14,title=='Final memory')
    label(24,220,'Weight of the memory eventually selected on the first movement',16,True)
    for i,block in enumerate(blocks):
        k = int(next(iter(block['counts'])))
        color = COLORS[k]
        x = 197+89*i
        label(x,105,block['task'].title()+' '+str(block['group']+1),14,True,'middle')
        label(x,133,sum(block['counts'].values()),15,False,'middle')
        for y,v in zip((167,252,292,332,372),[1]+[block['posterior'][j] for j in (0,1,2,4)],strict=True):
            lines.append(f'<rect x="{x-39}" y="{y-17}" width="78" height="34" fill="{color}" '
                         f'fill-opacity="{.06+.94*v:.3f}" rx="3"/>')
            text = 'ABC'[k] if y==167 else f'{100*v:.1f}%'
            label(x,y+5,text,15,True,'middle',INK if v<.65 else 'white')
    label(22,423,'The preceding winner begins with 90% weight. The first movement in the first block starts from a single prior.')
    label(22,449,'After a switch, the new read updates the weights for the next prediction. Earlier errors remain in the score.')
    label(22,475,'Only the selected memory keeps the completed movement. Percentages are rounded.',13,False,c=GRAY)
    return '\n'.join(lines+['</g></svg>',''])


if __name__=='__main__':
    with SVG.open('x') as f:
        f.write(figure(json.loads(OUT.read_bytes())))
