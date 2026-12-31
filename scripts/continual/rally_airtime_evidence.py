"""CL1957. Native contact corroboration and paired timing display."""
from pathlib import Path
import html
import json

import numpy as np

from .rally_airtime_report import ROOT, RESULTS, source, response, paths

FIGURE = ROOT/'timing.svg'
DETAILS = ROOT/'contacts.json'


def contacts(p, side):
    opening, nxt = p['placements']['delivered'][:2]
    arm = opening['near_contact']
    other = nxt['far_contact']
    actual = nxt['near_contact']
    packet = 60.*arm['time']+side['first']
    assert abs(packet-round(packet)) < 1.e-5 and p['obs'][round(packet)][1][4] < -.85
    return dict(ball=other['ball'], racket=other['racket'], incoming=other['incoming'],
                until_touch=None if not actual else 60.*actual['time']-packet)


def analyze(data, rows, games):
    measures, sample = [], []
    for i, (a, b, row) in enumerate(zip(games, rows, data['rows'], strict=True)):
        p, = a['points']
        assert i == row['i'] == b['i'] and p['card'] == b['card']
        pair = [contacts(v, s) for v, s in zip((p, b), row['sides'])]
        delta = {k: np.subtract(pair[1][k], pair[0][k]).tolist() for k in ('ball', 'racket', 'incoming')}
        old, new = row['sides']
        delta.update({k: new[k]-old[k] for k in ('award', 'first', 'lead', 'far', 'total')})
        if all(s['until_touch'] is not None for s in pair):
            sample.append([pair[1]['until_touch']-pair[0]['until_touch'], delta['lead']])
        measures.append(dict(i=i, delta=delta, pair=pair, legal=int(new['won'])-int(old['won'])))
    distribution = {k: np.percentile([r['delta'][k] for r in measures], [10, 25, 50, 75, 90],
                                     axis=0).tolist() for k in measures[0]['delta']}
    assert sorted(r['i'] for r in measures if r['legal'] > 0) == data['gained']
    assert sorted(r['i'] for r in measures if r['legal'] < 0) == data['displaced']
    return dict(rows=measures, changes=distribution, shared_touches=len(sample),
                contact_and_forecast=np.percentile(sample, [10, 25, 50, 75, 90], axis=0).tolist())


def chart(data):
    ink, gray, teal, red = '#182e42', '#50677c', '#00796d', '#a83723'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 610" width="1080" height="610">',
             '<title>CL1957 physical reply timing</title>',
             '<desc>The opening award moved later in every pair. Time after seeing the next '
             'ball decreased slightly at the median.</desc>',
             '<rect width="1080" height="610" fill="#fafbf9"/>']

    def label(x, y, text, size=15, color=ink, weight=400, anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans" '
                     f'font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(text)}</text>')

    def line(x, y, xx, yy, color, width=1):
        parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" '
                     f'stroke="{color}" stroke-width="{width}"/>')

    def x(v):
        return 620.+12.8*v

    label(38, 43, 'A later landing gave little extra time to reach the reply', 28, ink, 700)
    label(38, 78, '24 paired opening changes against TT2260   ·   CL909 training games   ·   60 control reads per second',
          16, gray)
    label(38, 132, 'Elapsed interval', 16, gray, 700)
    label(620, 110, 'Paired difference in reads', 15, gray, 700, 'middle')
    label(1038, 132, 'Median', 16, gray, 700, 'end')
    for tick in range(-25, 21, 5):
        label(x(tick), 136, f'{tick:+d}' if tick else '0', 14, gray, anchor='middle')
        line(x(tick), 144, x(tick), 502, gray if tick == 0 else '#d6dfe4', 1.5 if tick == 0 else 1.)
    entries = [('Our contact to landing', 'award'), ('Our contact to rival hit', 'far'),
               ('Our hit to first inward read', 'first'), ('Inward read to cue plane', 'lead'),
               ('Our contact to cue plane', 'total')]
    for j, (name, key) in enumerate(entries):
        y = 183+70*j
        label(38, y+6, name, 16, ink, 700)
        median = round(data["changes"][key][2], 8)
        line(x(median), y-25, x(median), y+25, ink, 3)
        label(1038, y+6, f'{median:+.2f}', 18, ink, 700, 'end')
        # Stagger close points vertically without changing the measured value.
        last = [-100.] * 7
        for r in sorted(data['rows'], key=lambda row: row['delta'][key]):
            xx = x(r['delta'][key])
            lane = next((k for k, prev in enumerate(last) if prev+9. < xx), int(np.argmin(last)))
            last[lane] = xx
            yy = y+[0., -7., 7., -14., 14., -21., 21.][lane]
            color = {0: '#8298ac', 1: teal, -1: red}[r['legal']]
            parts.append(f'<circle cx="{xx:.2f}" cy="{yy}" r="4.2" fill="{color}" '
                         f'stroke="#fff" stroke-width=".7"><title>Pair {r["i"]+1} '
                         f'{r["delta"][key]:+.2f} reads</title></circle>')
    line(38, 520, 1040, 520, '#c8d4db')
    for xx, text, color in [(38, 'Same next award', '#8298ac'), (276, 'Gained next award', teal),
                            (530, 'Lost next award', red)]:
        parts.append(f'<circle cx="{xx+6}" cy="547" r="5.5" fill="{color}"/>')
        label(xx+21, 553, text)
    line(787, 537, 787, 557, ink, 3)
    label(804, 553, 'Paired median')
    label(38, 586, 'The cue plane time uses the public forecast. The player touched both next balls in 22 pairs.',
          15, gray)
    return '\n'.join(parts+['</svg>'])+'\n'


def run():
    assert not DETAILS.exists() and not FIGURE.exists()
    data = json.loads(RESULTS.read_bytes())
    assert all(source.digest(k) == v for k, v in data['pins'].items())
    files = {Path(__file__), RESULTS, *map(Path, data['pins'])}
    detail = analyze(data['physical']['909'], source.read(response.OUT)['rows'],
                     source.read(source.PRACTICE)['games'])
    detail.update(cpu=paths.cpu(), pins=source.pins(files))
    DETAILS.write_text(json.dumps(detail, indent=2, allow_nan=False)+'\n')
    FIGURE.write_text(chart(detail))


if __name__ == '__main__':
    run()
