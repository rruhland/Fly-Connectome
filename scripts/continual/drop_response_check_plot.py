"""CL1778. Plot the sensitivity of the eight apparent second lows."""
import gzip
import json
from pathlib import Path

ROOT = Path('artifacts/cl1778_drop_response_check')


def chart():
    rows = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))['desk']
    laws = json.loads((ROOT/'laws.json').read_bytes())['rows']
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 594" role="img">',
             '<title>Desk 65 apparent second rebounds</title>',
             '<desc>Minimum extra speed exceeds 50 mm/s on four narrow readings and two wide readings. '
             'Absolute required speed at constant .62 is especially high on 55.</desc>',
             '<rect width="1020" height="594" rx="10" fill="#fbfcfd"/>',
             '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#182f46">']
    blue, rust, muted, light = '#156c78', '#a94226', '#55697a', '#d6e0e7'

    def label(x, y, content, size=14, *, weight=400, color='#182f46', anchor='start'):
        halo = 'paint-order="stroke" stroke="#fbfcfd" stroke-width="4" ' if size == 13 else ''
        lines.append(f'<text {halo}x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{color}" text-anchor="{anchor}">{content}</text>')

    def line(x, y, z, w, color=light, width=1):
        lines.append(f'<line x1="{x}" y1="{y}" x2="{z}" y2="{w}" stroke="{color}" '
                     f'stroke-width="{width}" stroke-linecap="round"/>')

    def dot(x, y, color, fill=False):
        lines.append(f'<circle cx="{x}" cy="{y}" r="5" stroke="{color}" '
                     f'fill="{color if fill else "#fbfcfd"}" stroke-width="2.5"/>')

    label(30, 39, 'Desk 65  /  What would a 45 mm rise require?', 24, weight=700)
    label(30, 67, 'Second visible low, vertical model, unchanged incoming ball and contact geometry. All speeds in mm/s.', color=muted)
    line(30, 86, 990, 86)
    label(30, 119, 'ID', 16, weight=700)
    label(106, 119, 'Minimum extra blade speed', 17, weight=700)
    label(548, 119, 'Absolute blade speed at fixed .62', 17, weight=700)
    dot(112, 144, muted)
    label(126, 149, '3 mm error', color=muted)
    dot(264, 144, rust, True)
    label(278, 149, '5 mm and scale stress', color=rust)
    line(550, 144, 575, 144, blue, 5)
    label(588, 149, 'Range with 5 mm and scale stress', color=blue)
    for i in range(5):
        x = 112+87*i
        line(x, 167, x, 471, '#9eafbb' if i==1 else light)
        label(x, 494, str(i*50), color=muted, anchor='middle')
    for i in range(7):
        x = 550+66*i
        line(x, 167, x, 471, '#8196a7' if i==2 else light, 2 if i==2 else 1)
        label(x, 494, str((i-2)*100), color=muted, anchor='middle')
    for j, (row, model) in enumerate(zip(rows, laws, strict=True)):
        y = 185+38*j
        label(30, y+5, str(row['id']), weight=700)
        p = row['cases']
        b = 112+1.74*p['wide']['extra_min']
        if 'extra_min' in p['gap']:
            a = 112+1.74*p['gap']['extra_min']
            line(a, y-4, b, y+4, muted, 1.7)
            dot(a, y-4, muted)
        else:
            label(133, y+4, 'no two-clock fit at 3 mm', 13, color=muted)
        dot(b, y+4, rust, True)
        lo, hi = model['all']['constant']['required']
        a, z = 682+.66*lo, 682+.66*hi
        line(a, y, z, y, blue, 5)
        label(a-11, y+5, str(round(lo)), 13, color=blue, anchor='end')
        label(z+11, y+5, str(round(hi)), 13, color=blue)
    line(30, 513, 990, 513)
    label(30, 541, 'A zero minimum leaves the change unresolved. Negative absolute speed means downward motion.', color=muted)
    label(30, 566, '52 projects past the nominal disk. The short arc on 56 fails a longer fit. Neither confirms physical contact.', color=muted)
    return '\n'.join(lines+['</g>', '</svg>', ''])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    file = ROOT/'second.svg'
    svg = chart()
    if parser.parse_args().record:
        with file.open('x') as out:
            out.write(svg)
    elif file.read_text() != svg:
        raise ValueError('Plot differs')
