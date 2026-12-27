"""CL1795. Show signed changes in apparent radius, including missing lessons."""
import json
from math import sqrt

from .side_realism import LOSSES, ROOT, SCENES


def shift(item):
    data = item['local']
    if data and data['area'] is not None and data['mark']:
        return (sqrt(data['mark']['area'])-sqrt(data['area']))*data['radius']


def draw():
    trials = [json.loads((ROOT/f'trial-{i}.json').read_bytes()) for i in LOSSES]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 510" width="1140" height="510">',
           '<title>Apparent radius changes on six fast drops, with per-drop color</title>',
           '<desc>The shaded region is the acceptance band. A change in camera response reverses '
           'which image the detector accepts on the first three drops.</desc>',
           '<rect width="1140" height="510" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#15283b">']

    def label(x, y, text, size=15, align='start', weight=400, color='#15283b'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
                   f'font-weight="{weight}" fill="{color}">{text}</text>')

    def symbol(x, y, real):
        if real:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#006697"/>')
        else:
            svg.append(f'<path d="M {x} {y-7} l 7 7 -7 7 -7 -7 Z" fill="#bd4515"/>')

    label(30, 40, 'Changing the camera response can reverse the area check', 27, weight=700)
    label(30, 72, 'Apparent radius minus the earlier estimate in pixels. Each row compares two images of the same exposure.', 17)
    symbol(38, 108, True)
    label(53, 113, 'Genuine ball')
    symbol(223, 108, False)
    label(239, 113, 'Ball moved 40 mm closer')
    svg.append('<rect x="519" y="99" width="22" height="17" fill="#d7ebda"/>')
    label(550, 113, 'Accepted within ±0.75 px')
    label(30, 164, 'Drop', 17, weight=700)
    for n, trial in enumerate(trials):
        label(30, 204+n*38, trial['seed'])
    for k, (name, title) in enumerate(zip(SCENES, ('Original', 'Gamma 2.2', 'Gamma 2.2 + shading'), strict=True)):
        origin = 216 + k*333

        def x(value):
            return origin + 44*value

        label(x(1.25), 164, title, 17, 'middle', 700)
        svg.append(f'<rect x="{x(-.75)}" y="181" width="66" height="228" fill="#d7ebda"/>')
        svg.append(f'<path d="M {origin} 181 V 409" stroke="#72987d" stroke-width="1.5"/>')
        for n, trial in enumerate(trials):
            y = 199+n*38
            svg.append(f'<path d="M {x(-2)} {y} H {x(4.5)}" stroke="#d2dbe3"/>')
            row = trial['records'][1]['cameras'][name]
            a, b = shift(row['genuine']), shift(row['right'])
            if a is None and b is None:
                assert not row['genuine']['local']['n']
                svg.append(f'<rect x="{x(1.25)-94}" y="{y-13}" width="188" height="26" fill="white"/>')
                label(x(1.25), y+5, 'No earlier area', 14, 'middle', color='#596674')
            else:
                assert -2 <= a <= 4.5 and -2 <= b <= 4.5
                svg.append(f'<path d="M {x(a)} {y} H {x(b)}" stroke="#8999a9" stroke-width="2"/>')
                symbol(x(a), y, True)
                symbol(x(b), y, False)
        for v in range(-2, 5):
            label(x(v), 434, v, 14, 'middle', color='#455765')
    label(30, 478, 'These are the six historical misses. The detector found a center in each genuine image before checking area.', 16)
    svg.append('</g></svg>')
    return '\n'.join(svg)+'\n'


if __name__ == '__main__':
    with (ROOT/'radius.svg').open('x') as out:
        out.write(draw())
