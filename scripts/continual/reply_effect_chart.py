"""CL1829. Display the paired follow-up outcomes by forecast and height."""
import gzip
import json
from pathlib import Path

ROOT = Path('artifacts/cl1829_reply_effect')


def render(data):
    panels = ('recorded', 'wait', 'remove', 'exchange')
    headings = ('Actual movement', 'Wait for cue', 'Remove error', 'Swap errors')
    order = sorted(range(len(data['heights'])), key=data['heights'].__getitem__)
    pairs = [(a, b) for a, b in zip(data['rows'][::2], data['rows'][1::2], strict=True)]
    pairs.sort(key=lambda p: (p[0]['cause'] != 'revision', p[0]['i'] not in (13, 15), p[0]['i']))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="748" viewBox="0 0 1030 748" role="img">',
           '<title>Next returns at matched incoming height shifts</title>',
           '<desc>Each pair compares the incoming reply after fixed early motion with the reply '
           'after a velocity revision. A dark frame marks the original height. Teal indicates an award.</desc>',
           '<rect width="1030" height="748" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#17324b">']

    def label(x, y, s, size=14, weight=400, align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{s}</text>')

    label(24, 32, 'Was the next shot easier to return?', 23, 700)
    label(24, 59, 'Each strip changes only incoming height, from −1 to +1 mm. The outlined square is the original height.', 15)
    colors = ('#d5dce6', '#0d766d')
    for x, s, color in ((24, 'Award', colors[1]), (135, 'Fault', colors[0])):
        svg.append(f'<rect x="{x}" y="77" width="14" height="14" rx="2" fill="{color}"/>')
        label(x+20, 90, s)
    label(243, 90, 'Top row follows the fixed player’s shot. Bottom row follows the raw player’s shot.')
    columns = [166, 379, 592, 805]
    for title, left in zip(headings, columns):
        label(left+88, 122, title, 15, 600, 'middle')
    for i, pair in enumerate(pairs):
        y = 165+i*56+(34 if i >= 7 else 0)
        if i in (0, 7):
            label(24, y-16, 'Velocity revision' if not i else 'Earlier gain', 14, 700)
        label(29, y+25, f"Start {pair[0]['i']}", 14, 600)
        for row, sample in enumerate(pair):
            top = y+row*21
            assert sample['role'] == ('fixed', 'raw')[row]
            label(145, top+14, ('Fixed', 'Raw')[row], 13, 400, 'end')
            for name, left in zip(panels, columns):
                for k, j in enumerate(order):
                    win = sample['own']['wins'][j][data['modes'].index(name)]
                    border = 'stroke="#06152d" stroke-width="2"' if not data['heights'][j] else ''
                    svg.append(f'<rect x="{left+20*k}" y="{top}" width="17" height="17" rx="2" '
                               f'fill="{colors[win]}" {border}/>')
    label(24, 722, 'CL1829   ·   Replayed arrivals, with later camera estimates used only in the two diagnostic columns at right.', 14)
    return '\n'.join(svg+['</g>', '</svg>', ''])


if __name__ == '__main__':
    data = json.loads(gzip.decompress((ROOT/'trials.json.gz').read_bytes()))
    with (ROOT/'next.svg').open('x') as f:
        f.write(render(data))
