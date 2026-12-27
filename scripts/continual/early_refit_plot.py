"""CL1696. Show every complete miss and every fitted movement on it."""
from .early_refit_score import ROOT, TRIALS, read

OUT = ROOT/'misses.svg'
INK, GRAY, FAULT, NOMINAL, STABLE = '#173246', '#dce2e7', '#da7548', '#5f5eb0', '#006c61'


def chart(rows):
    records = [r for r in rows if not r['hit'][0]]
    assert len(records)==28 and all(r['fits'] and not any(r['hit'][:4]) for r in records)
    records.sort(key=lambda r:r['lead'])
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 882 916">',
             '<title>Three of 28 complete misses became legal with early motion and a new strike</title>',
             '<rect width="882" height="916" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    def label(x,y,s,size=14,bold=False,anchor='start'):
        weight = 'bold' if bold else 'normal'
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{INK}" text-anchor="{anchor}">{s}</text>')
    def box(x,y,color):
        parts.append(f'<rect x="{x-14}" y="{y-9}" width="28" height="18" rx="2" fill="{color}"/>')
    label(22,35,'Only three of 28 complete misses became legal',23,True)
    label(22,61,'All ordinary strikes missed. Each group shows three new strikes ranked by predicted cost.',15)
    for x,s,c in [(38,'Miss',GRAY),(158,'Contact fault',FAULT),(347,'Legal at one or two heights',NOMINAL),
                  (630,'Legal at all three',STABLE)]:
        box(x,92,c)
        label(x+21,97,s)
    for x,s in [(24,'Panel'),(101,'Launch'),(191,'Leg'),(247,'Lead'),(308,'Gap')]:
        label(x,140,s,14,True)
    origins = [392,518,644,770]
    for x,s in zip(origins, ('Wait','Frozen','Rotated','Continual'), strict=True):
        label(x+34,130,s,15,True,'middle')
        for j in range(3):
            label(x+34*j,150,str(j+1),13,True,'middle')
    for k,r in enumerate(records):
        y = 172+k*24
        if any(r['stable']):
            parts.append(f'<rect x="14" y="{y-11}" width="852" height="22" fill="#e7f6f1"/>')
        for x,v in [(66,r['panel']),(156,r['id']),(213,r['leg']),(274,r['lead']),
                    (338,round(1000*r['radius']))]:
            label(x,y+5,str(v),14,any(r['stable']),'end')
        for i,x in enumerate(origins):
            for j in range(3):
                h = 4+3*i+j
                color = STABLE if r['stable'][h] else NOMINAL if r['legal'][h] else (
                        FAULT if r['hit'][h] else GRAY)
                box(x+34*j,y,color)
    label(23,864,'Lead counts 60 Hz reads before the ordinary cue. Gap is the original predicted transverse error in mm.')
    label(23,890,'Test heights were nominal and ±1 mm at the first inward observation. Each square uses one fixed movement.')
    return '\n'.join(parts+['</g></svg>',''])


if __name__=='__main__':
    with OUT.open('x') as stream:
        stream.write(chart(read(TRIALS)['rows']))
