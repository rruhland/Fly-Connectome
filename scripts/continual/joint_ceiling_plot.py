"""Draw paired movement and return counts directly from the CL1789 reports."""
import json
from pathlib import Path

ROOT = Path('artifacts/cl1789_joint_ceiling')


def figure():
    prep = json.loads((ROOT/'preparation.json').read_text())['groups']
    cue = json.loads((ROOT/'coupling.json').read_text())['groups']['cue']
    rows = [('Early approach', prep['prepared']), ('Wait for cue', prep['wait']),
            ('CL908 at cue', prep['single']), ('CL908 on CL510', cue)]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="370" viewBox="0 0 960 370">',
             '<title>Wrist flex redistribution on historical table approaches</title>',
             '<rect width="960" height="370" fill="#f7f8f4"/>',
             '<g font-family="Verdana, sans-serif" fill="#1f3348">']

    def label(x, y, value, size=15, weight=400, color='#1f3348'):
        parts.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" '
                     f'fill="{color}">{value}</text>')

    label(25, 36, 'Moving some wrist demand earlier', 23, 700)
    label(25, 64, 'Native simulation at 60 Hz', 14)
    blue, green = '#536784', '#007564'
    label(503, 36, 'Ordinary', 16, 700, blue)
    label(664, 36, 'Wrist flex adjusted', 16, 700, green)
    label(25, 102, 'Approaches', 14, 700)
    label(260, 102, 'Rapid measured turns', 14, 700)
    label(636, 102, 'Legal', 14, 700)
    label(736, 102, 'Stable', 14, 700)
    label(840, 102, 'RMS rad/s', 14, 700)
    scale = 265/max(sum(rec['roles']['ordinary']['motion']['measured']['rapid']) for _, rec in rows)
    for i, (name, group) in enumerate(rows):
        y = 110+54*i
        parts.append(f'<path d="M25 {y}H935" stroke="#d4ddd9"/>')
        label(25, y+21, name, 15, 700)
        label(25, y+40, f'{group["n"]} approaches', 13)
        for j, (role, color) in enumerate((('ordinary', blue), ('flex', green))):
            a = group['roles'][role]
            m = a['motion']['measured']
            count = sum(m['rapid'])
            at, width = y+20*j+20, count*scale
            parts.append(f'<rect x="260" y="{at-10}" width="{width:.1f}" height="10" fill="{color}"/>')
            label(round(269+width), at, count, 14, 700, color)
            for x, val in ((636, a['legal']), (736, a['stable']), (840, f"{m['speed']:.3f}")):
                label(x, at, val, 14, 700, color)
    label(25, 353, 'Stable means legal at the original release height and both ±1 mm shifts. Compare within each pair.', 14)
    parts.append('</g></svg>')
    return '\n'.join(parts)+'\n'


if __name__ == '__main__':
    with (ROOT/'turns.svg').open('x') as f:
        f.write(figure())
