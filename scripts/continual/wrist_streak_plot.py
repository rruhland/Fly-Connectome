"""CL1788. Plot the exact simulated wrist measurements used by the two tests."""
from base64 import b64decode
from io import BytesIO

from .wrist_streak_component import ROOT, render


def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    original = render.load(ROOT/'results.json.gz')['events']
    revised = render.load(ROOT/'component.json.gz')['events']
    ink, dim = '#132c46', '#416079'
    fig = plt.figure(figsize=(9.2, 11), dpi=140, facecolor='white')
    def label(x, y, text, size=11, weight='normal', color=ink, align='left'):
        fig.text(x, y, text, fontsize=size, weight=weight, color=color, va='center', ha=align)
    label(.043, .96, 'Four interrupted drops on one arm', 21, 'bold')
    label(.043, .919, 'Simulation at the first missing side mark. Each row uses the same wrist camera and timing.',
          10, color=dim)
    label(.043, .888, 'White ring   prediction tolerance', 10, 'bold')
    label(.405, .888, '+   original detector', 10, 'bold', '#873e77')
    label(.67, .888, '◆   color centroid', 10, 'bold', '#00757b')
    centers = (.270, .533, .796)
    cases = ('original', 'stationary', 'down')
    for x, title in zip(centers, ('Original exposure','Stationary substitute','20 mm lower'), strict=True):
        label(x,.84,title,12,'bold',align='center')

    for row, i in enumerate(range(4,8)):
        event, = [r for r in original if r['index']==i and r['slot']==0 and r['name']=='original']
        graded, = [r for r in revised if r['index']==i and r['slot']==0 and r['name']=='original']
        measured = render.load(ROOT/f'component-{i}.json.gz')['records']
        stream = render.load(ROOT/f'view-{i}.json.gz')['stream']
        view, = [f for f in stream if f['stamp']==event['wrist']]
        y = .738-row*.193
        label(.026, y+.012, str(event['seed']), 10, 'bold')
        label(.026, y-.009, f"{event['wrist']*1000:.0f} ms", 9, color=dim)
        for x, case in zip(centers, cases, strict=True):
            a = view['original'] if case=='original' else view['cases'][case]
            b = measured[a['digest']]
            pic = b['illustration']
            ax = fig.add_axes([x-.093, y-.078, .186, .156])
            ax.imshow(plt.imread(BytesIO(b64decode(pic['png'])), format='png'), interpolation='nearest')
            ax.set_axis_off()
            def pos(mark):
                return mark[0]-pic['left'], mark[1]-pic['top']
            for color, width in ((ink,2.1), ('white',1.25)):
                ax.add_patch(Circle(pos(event['points']['carry']), event['radius']/2,
                                    fill=False, color=color, lw=width))
            for item, shape, hue in ((b, 'D', '#38f6eb'), (a, '+', '#810a6a')):
                if item['ball']:
                    ax.plot(*pos(item['ball']), marker=shape, color=hue, ms=9 if shape=='+' else 5,
                            mec=hue if shape=='+' else ink, mew=2 if shape=='+' else .9)
            def result(mode):
                q = graded['exams'][mode][case]
                return 'match' if q['match'] else 'miss' if q['measured'] else 'absent'
            label(x,y-.089,result('original')+'   /   '+result('component'), 9, 'bold', align='center')
    label(.043,.043,'Under each image, the first result uses the original detector and the second uses the color centroid.',10)
    label(.043,.022,'Both require the streak check. Times are wrist host stamps relative to simulated release. No motion changed.',
          9, color=dim)
    buffer = BytesIO()
    fig.savefig(buffer, format='png')
    plt.close(fig)
    return buffer.getvalue()


if __name__=='__main__':
    png = draw()
    target = ROOT/'wrist.png'
    if target.exists():
        assert png == target.read_bytes()
    else:
        with target.open('xb') as f:
            f.write(png)
    print('CPU seconds', render.cpu())
