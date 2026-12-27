"""CL1769. Per-axis delay accuracy beside paired behavior."""
from html import escape
import json

from .broad_table_audit import ROOT, REPORT

NAMES = [('inverse', 'All joints fitted'), ('mono', 'Each joint fitted'), ('raw', 'Measured travel'),
         ('prefix', 'Current approach only'), ('reset', 'Reset on each launch'), ('one', 'Always one read')]


def figure(data):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="976" height="640" viewBox="0 0 976 640">',
           '<title>Accuracy of command timing by joint and resulting returns</title>',
           '<rect width="976" height="640" fill="#fbfaf6"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=14, bold=False, centered=False, color='#1a3439'):
        align = 'middle' if centered else 'start'
        weight = 'bold' if bold else 'normal'
        out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(str(text))}</text>')

    label(28, 37, 'Which joints arrived late?', 26, True)
    label(28, 64, 'Cells show the percentage of approaches with the correct delay on that joint.', 16)
    for index, (name, group) in enumerate([('Delays introduced and removed', data['original']['groups']['changed']),
                                            ('Different delays with a constant mean', data['alternating']['all'])]):
        y = 102+index*252
        n = group['n']
        label(28, y, f'{name}  ·  {n} affected approaches', 17, True)
        cols = ['Pan', 'Shoulder', 'Elbow', 'Pitch', 'Roll', 'All five', 'Legal', 'Stable']
        for j, title in enumerate(cols):
            label(282+86*j, y+28, title, 13, True, True)
        for i, (role, title) in enumerate(NAMES):
            r = group['roles'][role]
            line = y+49+29*i
            label(28, line+5, title, 14, role == 'raw')
            for j, value in enumerate([*r['exact'], r['all_exact'], r['legal'], r['stable']]):
                x = 282+86*j
                if j < 6:
                    p = value/n
                    c = '#b14a2c' if p < .5 else '#00625b'
                    out.append(f'<rect x="{x-41}" y="{line-13}" width="82" height="26" '
                               f'fill="{c}" fill-opacity="{.14+.8*abs(2*p-1):.3f}"/>')
                    label(x, line+5, f'{p:.0%}', 14, True, True,
                          '#fff' if abs(2*p-1) > .6 else '#1a3439')
                else:
                    label(x, line+5, value, 15, role == 'raw', True)
    label(28, 603, 'Legal and stable columns count returns. Stable requires success at all three tested heights.', 13)
    label(28, 624, 'Simulated interventions on the same historical approaches. Later visual readings were held fixed.', 13)
    out.append('</g></svg>')
    return '\n'.join(out)+'\n'


if __name__ == '__main__':
    with (ROOT/'joints.svg').open('x') as stream:
        stream.write(figure(json.loads(REPORT.read_bytes())))
