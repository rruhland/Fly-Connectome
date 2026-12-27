"""CL1732. Two direct alternatives on the arm's shared measured interval."""
from .moving_pairs_score import ROOT, NATIVE, load
import numpy as np

INK, GRAY, ACTION = '#152e40', '#8b9fb0', '#007a6c'


def chart(rows):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 655">',
           '<title>One stable rescue selected, one skipped</title>',
           '<rect width="1060" height="655" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=15, bold=False, anchor='start'):
        weight = 'bold' if bold else 'normal'
        out.append(f'<text x="{x}" y="{y}" fill="{INK}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    def line(x0, y0, x1, y1, c, w=1):
        out.append(f'<path d="M{x0} {y0} L{x1} {y1}" stroke="{c}" stroke-width="{w}"/>')

    label(22, 36, 'One stable rescue selected, one skipped', 25, True)
    label(22, 66, 'Measured joint speeds on the shared interval. The arm missed both balls with the ordinary ending.', 16)
    for x, c, s in ((24, GRAY, 'Ordinary'), (186, ACTION, 'Direct correction'), (442, '#cf853b', 'Ordinary cue')):
        line(x, 94, x+32, 94, c, 3)
        label(x+42, 99, s)
    label(688, 99, 'Each row spans −3 to +3 rad/s')
    for i, name in enumerate(('Pan', 'Shoulder', 'Elbow', 'Wrist', 'Roll')):
        label(22, 207+83*i, name, 15, True)
    for side, (uid, caption) in enumerate(((11580, 'Selected'), (4708, 'Skipped'))):
        row, = [r for r in rows if r['id'] == uid and r['leg'] == 5]
        assert row['hit'] == [False, True] and all(row['shifted'])
        origin = 118+468*side
        label(origin+219, 142, f'{caption} on {uid}, leg 5', 17, True, 'middle')
        def x(t):
            return origin+7*(t+21)
        line(x(0), 156, x(0), 570, '#cf853b', 2)
        n = min(map(len, row['q']))
        for i in range(5):
            mid = 202+83*i
            line(x(-21), mid, x(41), mid, '#dee6eb')
            for q, color in zip(row['q'], (GRAY, ACTION), strict=True):
                v = np.diff(np.array(q[:n])[:, i])*60
                assert np.max(abs(v)) <= 3.
                points = ' '.join(f'{x(t-row["lead"]+.5):.1f},{mid-11*a:.2f}' for t,a in enumerate(v))
                out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for t in (-18, 0, 18, 36):
            label(x(t), 596, round(t*1000/60), 14, False, 'middle')
    label(568, 632, 'Time from decision cue, ms', 15, True, 'middle')
    return '\n'.join(out+['</g></svg>', ''])


if __name__ == '__main__':
    with (ROOT/'movement.svg').open('x') as f:
        f.write(chart(load(NATIVE)['rows']))
