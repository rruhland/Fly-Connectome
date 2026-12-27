"""CL1912. A single public prefix and two forward/back responses in plan view."""
import numpy as np

from .forked_intercept_exchange import ROOT, OUT, read


def render(rows, model, shift):
    common = min(r['read'] for r in rows)
    colors = ('#0c726a', '#b34322')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 498" '
           'font-family="system-ui,sans-serif" fill="#203747">',
           '<title>One turn of the base keeps two opposite shots within reach</title>',
           '<rect width="930" height="498" fill="#f5f8fb"/>']

    def label(x, y, text, size=14, color='#203747', align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{align}">{text}</text>')

    def path(x, y, color, width=3):
        coords = ' '.join(f'{a:.2f},{b:.2f}' for a, b in zip(x, y))
        svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-linecap="round" '
                   f'stroke-linejoin="round" stroke-width="{width}" fill="none"/>')

    label(28, 37, 'One preparation kept both shots within reach', 25)
    label(28, 65, 'Start 2, follow-up 7    /    The player chose its next movement after observing the incoming ball.')
    for x, s, color in zip((32, 292, 568), ('Shared preparation', 'Original reply', 'Opposite reply'),
                           ('#203747', *colors)):
        path([x, x+28], [97, 97], color, 4)
        label(x+42, 102, s, 15)
    label(70, 145, 'Measured pan angle (rad)', 17)
    label(530, 145, 'Blade center viewed from above', 17)
    for a in (-1, -.5, 0, .5, 1):
        y = 296-108*a
        label(53, y+5, f'{a:g}', align='end')
        path([68, 446], [y, y], '#d3dee6', 1)
    for t in range(0, 81, 20):
        label(70+4.6*t, 433, t, align='middle')
    label(258, 462, 'Read since preparation began', align='middle')
    svg.append('<rect x="522" y="163" width="375" height="87" fill="#dce9ed"/>')
    path([522, 897], [250, 250], '#9cb1bc', 1)
    label(535, 242, 'Table edge', 13)
    label(535, 433, 'Left')
    label(876, 433, 'Right', align='end')
    label(710, 462, 'Estimated from measured joints', align='middle')
    sx = lambda x: 705+516*x
    sy = lambda y: 250-398*(y+1.37)
    for c, r in zip(colors, rows, strict=True):
        e = next(a for a in r['events'] if a['kind'] == 'contact' and a['side'] == 1)
        q = np.array([a[2] for a in r['obs'][:e['step']-r['start']]])
        face = model.pose(q)[:, :3]+shift
        for x, y in [(70+4.6*np.arange(len(q)), 296-108*q[:, 0]), (sx(face[:, 0]), sy(face[:, 1]))]:
            path(x[:common+1], y[:common+1], '#203747')
            path(x[common:], y[common:], c)
            svg.append(f'<circle cx="{x[-1]}" cy="{y[-1]}" r="5" fill="{c}"/>')
    label(854, 194, 'Front', 15, colors[0], 'middle')
    label(545, 385, 'Back', 15, colors[1])
    label(808, 361, 'Start', 13)
    return '\n'.join([*svg, '</svg>', ''])


if __name__ == '__main__':
    from scripts.experimental import tt1065_rotary_transfer as body
    from .after_bounce_score import SHIFT
    with np.load(SHIFT) as prior, (ROOT/'options.svg').open('x') as f:
        f.write(render(read(OUT)['rows'][:2], body.Arm(), prior['shift']))
