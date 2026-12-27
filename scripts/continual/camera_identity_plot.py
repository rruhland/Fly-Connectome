"""Rebuild the CL1845 diagnostic figure from archived observations. Standard library."""
import argparse
import gzip
import json
from statistics import median

from .camera_identity_score import RESULT, ROOT


def svg(data):
    navy, quiet, grid = '#132c3a', '#455e6e', '#d4dfe3'
    orange, green = '#a2440d', '#006e64'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 438" width="1040" height="438" '
             'role="img" aria-labelledby="title desc">',
             '<title id="title">A change of sign on Desk 65 and narrow timing margins</title>',
             '<desc id="desc">All seven usable Desk side discrepancies were positive. Three of sixteen '
             'simulated discrepancies were positive. Six accepted two-camera flags could change with '
             'relative time shifts of less than four milliseconds.</desc>',
             '<rect width="1040" height="438" fill="#fbfaf7"/>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, value, size=14, color=navy, weight=400, align='start'):
        parts.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" text-anchor="{align}" '
                     f'fill="{color}" font-weight="{weight}">{value}</text>')

    def line(x, y, u, v, color=grid, width=1):
        parts.append(f'<path d="M{x:.2f} {y} L{u:.2f} {v}" stroke="{color}" stroke-width="{width}"/>')

    rows = data['rows']
    real = [v['z'] for v in data['real'].values() if v]
    sim = [r['pair']['error']['side'] for r in rows if r['pair']['error']['side'] is not None]
    times = [(v['seed'], v['portable']['timing']['margin_ms']) for v in rows if v['portable']['timing']]
    text(26, 33, 'SIDE VIEW', 14, orange, 700)
    text(549, 33, 'BOTH VIEWS', 14, green, 700)
    text(26, 64, 'All seven Desk gaps came out high', 21, weight=700)
    text(549, 64, 'A small time shift can flip a flag', 21, weight=700)
    text(26, 89, 'Signed difference at the inferred crossing, in held radii', color=quiet)
    text(549, 89, 'Smallest relative clock shift to the cutoff, in ms', color=quiet)
    line(520, 24, 520, 360)
    for v in range(-2, 3):
        x = 316 + 87*v
        line(x, 116, x, 298, quiet if v == 0 else grid, 1.5 if v == 0 else 1)
        text(x, 322, str(v).replace('-', '−'), color=quiet, align='middle')
    for y, name, dots, color in ((164, 'Desk 65', real, orange), (252, 'Simulation', sim, green)):
        text(26, y-1, name, color=color, weight=700)
        text(26, y+19, f'{sum(t>0 for t in dots)}/{len(dots)} positive', 13, quiet)
        line(142, y, 490, y)
        used = []
        for value in sorted(dots):
            x = 316 + 87*value
            offset = next(j for j in (0, -13, 13, -26, 26, -39, 39)
                          if all(j != dy or x-u > 13 for u, dy in used))
            used.append((x, offset))
            parts.append(f'<circle cx="{x:.2f}" cy="{y+offset}" r="6" fill="{color}"/>')
    text(26, 356, f'Medians   Desk +{median(real):.2f}    Simulation −{abs(median(sim)):.2f}', 15, weight=700)
    for v in range(5):
        x = 634 + 81*v
        line(x, 116, x, 298)
        text(x, 322, str(v), color=quiet, align='middle')
    for i, (seed, margin) in enumerate(times):
        y, u = 132 + i*30, 634 + margin*81
        text(549, y+5, seed, 14, quiet)
        line(634, y, u, y, green, 12)
        text(u+8, y+5, f'{margin:.2f}', 14, weight=700)
    text(549, 356, f'Median   {median(t for _,t in times):.2f} ms across six simulated flags', 15, weight=700)
    line(26, 375, 1014, 375)
    text(26, 399, 'CL1845   •   The side check assumes a moving face with uniform velocity. Two simulated approaches reversed early.', 13, quiet)
    text(26, 420, 'The timing check holds image content and delivery fixed. Neither comparison measures physical contact or camera latency.', 13, quiet)
    return '\n'.join([*parts, '</g></svg>', ''])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true')
    data = json.loads(gzip.decompress(RESULT.read_bytes()))
    content = svg(data)
    path = ROOT/'timing.svg'
    if p.parse_args().record:
        with path.open('x', encoding='utf-8') as f:
            f.write(content)
    else:
        assert path.read_text(encoding='utf-8') == content


if __name__ == '__main__':
    main()
