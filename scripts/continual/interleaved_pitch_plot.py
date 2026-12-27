"""CL1707. Plot mean paired prediction errors with the number of affected approaches."""
import json
from .interleaved_pitch_handoffs import OUT,ROOT

SVG = ROOT/'handoffs.svg'
INK,BLUE,RED,SHADE = '#1b3448','#146789','#b54929','#e2e9ed'


def plot(records):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 890 583">',
             '<title>Mean absolute pitch prediction errors before and after switching tasks</title>',
             '<rect width="890" height="583" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    def label(x,y,s,pt=14,bold=False,anchor='start',color=INK):
        w = 'bold' if bold else 'normal'
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{w}" '
                     f'font-size="{pt}" text-anchor="{anchor}">{s}</text>')
    def dot(x,y,c):
        lines.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" stroke="white" stroke-width="1" fill="{c}"/>')
    def stroke(x,y,a,b,c,w=1):
        lines.append(f'<line x1="{x:.2f}" y1="{y}" x2="{a:.2f}" y2="{b}" stroke="{c}" stroke-width="{w}"/>')
    label(24,34,'Updating on one task raised prediction error on the other',23,True)
    label(24,62,'Mean absolute pitch error in encoder counts per 30 Hz interval')
    for x,c,s in ((628,BLUE,'Before'),(738,RED,'After')):
        dot(x,57,c)
        label(x+13,62,s,14,True,color=c)
    for k,title,y,limit in [('test_table','After six bounce attempts, predict the next table block',104,5),
                             ('test_next_bounce','After 12 table launches, predict the next six bounce attempts',348,2)]:
        label(24,y,title,17,True)
        rows = [(r['group'],r[k]) for r in records if r[k]]
        label(24,y+29,'Updates',13,True)
        label(814,y+29,'Worsened',13,True,'middle')
        pos = lambda x:196+494*x/limit
        for x in range(6):
            tick = x*limit/5
            label(pos(tick),y+29,f'{tick:g}',13,False,'middle')
            stroke(pos(tick),y+37,pos(tick),y+38+43*len(rows),SHADE)
        for j,(g,row) in enumerate(rows):
            at = y+61+43*j
            a,b = row['mae']
            left,right = pos(a),pos(b)
            label(24,at+5,('Bounce ' if k=='test_table' else 'Table ')+str(g+1),14)
            stroke(left,at,right,at,'#78919e',3)
            dot(left,at,BLUE)
            dot(right,at,RED)
            label(left-11,at+5,f'{a:.3f}',14,True,'end',BLUE)
            label(right+11,at+5,f'{b:.3f}',14,True,'start',RED)
            label(814,at+5,f"{row['worse']} / {row['n']}",14,True,'middle')
    label(24,547,'Each pair uses the same upcoming movements. The horizontal scales differ between tasks.',13)
    label(24,568,'With and without bounce updates, the arm returned the same 182 of 228 balls at the table.',13)
    return '\n'.join(lines+['</g></svg>',''])


if __name__=='__main__':
    with SVG.open('x') as f:
        f.write(plot(json.loads(OUT.read_bytes())['records']))
