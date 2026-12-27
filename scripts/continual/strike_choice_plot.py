"""CL1727. Compare attempted refits with all paired opportunities."""
from html import escape
import json
from pathlib import Path

ROOT = Path('artifacts/cl1727_strike_choice')
INK = '#173246'
COLOR = {(False, False): '#9bafbf', (True, True): '#405976',
         (False, True): '#00796b', (True, False): '#db6040'}


def figure(rows):
    rows = sorted(rows, key=lambda r: r['gap'])
    assert len(rows) == 71
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 406">',
             '<title>All nine online refits were tried where both endings failed.</title>',
             '<desc>Each column is one warning sorted by ordinary gap. The online learner '
             'chose nine of the eleven largest gaps, missing all nine possible gains.</desc>',
             '<rect width="1120" height="406" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, s, size=15, bold=False, anchor='start'):
        weight = 'bold' if bold else 'normal'
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{INK}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def box(x, y, w, h, color):
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{color}"/>')

    label(24, 37, 'All nine online trials came from the eleven largest gaps', 25, True)
    label(24, 66, 'Each column represents one approach. Color shows what changing the ending did to the nominal award.', 16)
    for x, s, c in [(24, 'Both failed', (False, False)), (214, 'Both won', (True, True)),
                    (393, 'Gained a return', (False, True)), (615, 'Lost a return', (True, False))]:
        box(x, 89, 20, 18, COLOR[c])
        label(x+28, 104, s)
    box(840, 89, 20, 18, '#eef2f5')
    label(868, 104, 'Kept ordinary ending')

    start = 218
    for j, (name, mode) in enumerate((('All 71 alternatives', None), ('27 with frozen risk', 'frozen'),
                                      ('9 with updates', 'carry'))):
        y = 140+53*j
        label(24, y+23, name, 15, True)
        for i, row in enumerate(rows):
            picked = mode is None or row[mode]
            color = COLOR[tuple(row['legal'])] if picked else '#eef2f5'
            box(start+12*i, y, 10, 34, color)
    for i in range(0, 71, 10):
        x = start+12*i+5
        box(x-1, 289, 2, 7, INK)
        label(x, 316, round(rows[i]['gap']*1000, 1), 14, False, 'middle')
    label(645, 344, 'Ordinary projected gap in mm, sorted by rank', 15, True, 'middle')
    label(24, 384, 'Each choice uses only earlier awards. The top row includes paired results that the learner never received.', 15)
    return '\n'.join(lines+['</g></svg>', ''])


if __name__ == '__main__':
    data = json.loads((ROOT/'diagnosis.json').read_bytes())
    with (ROOT/'choice.svg').open('x') as out:
        out.write(figure(data['continual']['rows']))
