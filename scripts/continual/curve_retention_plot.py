"""CL1659. Paired movement of the rival landing on each original opponent draw."""
import json

from .curve_retention import ROOT, curve

PALETTE = {'gained':'#00795d', 'lost':'#bb4329', 'kept':'#8a9fb4', 'failed':'#584980'}
LABEL = {13551:(0,1,328),12062:(0,-1,372),11294:(1,-1,490),10669:(1,-1,547),
         10318:(1,1,538),11882:(1,1,280),11577:(1,-1,357),8139:(1,-1,487),10309:(1,1,605)}


def plot(records):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 744" width="1220" height="744">',
           '<title>Opponent landings after a changed opening stroke</title>',
           '<desc>Five rescues among six original misses. Three wins lost and no gains on 42 other openings.</desc>',
           '<rect width="1220" height="744" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#172f48">']

    def label(x,y,text,sz=17,bold=False,color='#172f48',align='start'):
        weight = 700 if bold else 400
        out.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{align}">{text}</text>')

    def line(x,y,p,q,c,w=1,dash='none'):
        out.append(f'<path d="M{x:.2f} {y:.2f}L{p:.2f} {q:.2f}" stroke="{c}" '
                   f'stroke-width="{w}" stroke-dasharray="{dash}" fill="none"/>')

    def circle(x,y,c,r,fill):
        out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" stroke="{c}" stroke-width="1.6" '
                   f'r="{r}" fill="{fill}"/>')

    label(37,43,'Where the next opponent reply landed',32,True)
    label(38,78,'Only the original draw for each start. The same player attempts the second return on each new flight.',18)
    for x,key,title in [(38,'gained','Gained'),(185,'lost','Lost'),(298,'kept','Kept'),(414,'failed','Failed both')]:
        circle(x+7,110,PALETTE[key],5,PALETTE[key])
        label(x+23,116,title,16)
    circle(692,110,'#243e56',5,'white')
    label(706,116,'Original opening',16)
    circle(910,110,'#243e56',5,'#243e56')
    label(925,116,'Coupled stroke and recovery',16)
    for idx,(title,rows) in enumerate(records):
        x0 = 37+586*idx
        mid = x0+279
        wins = [sum(row['scores'][k]['legal'] for row in rows) for k in ('original','coupled')]
        label(x0,162,f'{len(rows)} {title}   ·   {wins[0]} → {wins[1]} legal',20,True)
        top, scale = 185, 365
        out.append(f'<rect x="{x0}" y="{top}" width="558" height="500" fill="#f5f8fa" '
                   'stroke="#b5c4cd" stroke-width="1.5"/>')
        line(x0,top,x0+558,top,'#4f6d82',3)
        line(mid,top,mid,top+500,'#cbd9e2',1.4)
        label(x0+14,top+27,'NET',13,True,'#516b80')
        label(x0+14,top+480,'ARM END',13,True,'#516b80')
        def color(row):
            a,b = (row['scores'][k]['legal'] for k in ('original','coupled'))
            return ('kept' if a else 'gained') if b else ('lost' if a else 'failed')
        for row in sorted(rows,key=lambda r:(color(r)!='kept',color(r)!='failed')):
            group = color(row)
            c = PALETTE[group]
            v = [row['scores'][k]['reply'] for k in ('original','coupled')]
            pts = [(mid+x*scale,top-y*scale) for x,y in v]
            assert all(x0<x<x0+558 and top<y<top+500 for x,y in pts)
            faint = group=='kept'
            if row['uid'] in LABEL:
                which, side, y = LABEL[row['uid']]
                x = x0+85 if side<0 else x0+474
                p,q = pts[which]
                line(x-side*38,y-5,p,q,c,1.1,'3,4')
                label(x,y,row['uid'],16,True,c,'middle')
            line(*pts[0],*pts[1],c,1 if faint else 2.7)
            circle(*pts[0],c,3.5 if faint else 5.6,'white')
            circle(*pts[1],c,3 if faint else 4.3,c)
    label(38,723,'Each box shows the receiving half of the table from above. Numbers identify openings.',16)
    return '\n'.join([*out,'</g></svg>',''])


def main():
    prior = json.loads((curve.ROOT/'results.json').read_text())
    study = json.loads((ROOT/'results.json').read_text())
    earlier = [r for r in prior['rows'] if r['shift']==0]
    assert len(earlier)==6 and len(study['rows'])==42
    svg = plot([('selected misses',earlier),
                ('other openings',study['rows'])])
    (ROOT/'landings.svg').write_text(svg)


if __name__=='__main__':
    main()
