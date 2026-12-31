"""CL1951. Display all eight pan choices and all three paired outcomes."""
from html import escape
from .high_window_audit import ROOT, scores, source

CHART = ROOT / 'paired.svg'


def draw():
    rows = source.read(ROOT/'panel_914.json.gz')['rows']
    turns = [r for r in rows if r['details']['fixed']['sign']]
    assert len(turns) == 8
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 612" role="img">',
           '<title>High replies on the CL914 panel</title>',
           '<rect width="1000" height="612" fill="#fbfaf6"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" font-size="15">']

    def label(x, y, text, size=15, weight=400, fill='#152940', anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(str(text))}</text>')

    label(32, 43, 'Two high replies saved, two earlier wins lost', 28, 700)
    label(32, 73, 'CL914  /  All eight early pan decisions among 113 matched follow-ups', 17,
          fill='#445e73')
    for x, title in zip([32, 167, 265, 370, 540, 704, 813],
                        ['Start / leg', 'Estimate', 'Cue', 'Lead', 'Ordinary', 'New rule', 'Nominal result']):
        label(x, 119, title, 15, 700, anchor='middle' if 32 < x < 813 else 'start')
    for x, title in zip([167, 265, 370], ['height, m', 'height, m', 'reads']):
        label(x, 140, title, 13, fill='#445e73', anchor='middle')
    for x in [540, 704]:
        for offset, text in [(-43, '−1'), (0, '0'), (43, '+1')]:
            label(x+offset, 140, text, 13, fill='#445e73', anchor='middle')
    for i, r in enumerate(turns):
        m = r['m']
        y = 155+45*i
        if i%2 == 0:
            svg.append(f'<rect x="22" y="{y}" width="950" height="45" fill="#edf1f3"/>')
        estimate = r['details']['fixed']['prediction'][1]
        label(33, y+28, f"{m['i']} / {m['j']}", 16, 600)
        for x, text in [(167, f'{estimate:.3f}'), (265, f"{m['f'][1]:.3f}"), (370, m['t']-m['first'])]:
            label(x, y+28, text, 16, anchor='middle')
        for role, center in [('base', 540), ('fixed', 704)]:
            wins, _ = scores(r, role)
            for j, k in enumerate((1, 0, 2)):
                fill = '#087f6f' if wins[k] else '#bc5136'
                x = center+(j-1)*43
                svg.append(f'<circle cx="{x}" cy="{y+22}" r="11" fill="{fill}"/>')
                label(x, y+27, '+' if wins[k] else '−', 15, 700, '#fff', 'middle')
        old, new = (scores(r, name)[0][0] for name in ('base', 'fixed'))
        changed = old != new
        result = ('Saved' if new else 'Lost') if changed else ('Retained' if new else 'Missed')
        color = ('#087f6f' if new else '#bc5136') if changed else '#445e73'
        label(813, y+28, result, 16, 700 if changed else 400, color)
    label(32, 553, 'Green + means a legal return. Red − means a fault. Columns show cue height shifts in mm.',
          15, fill='#445e73')
    label(32, 580, 'Lead counts readings between the first incoming packet and the cue. Starts are zero-based.',
          15, fill='#445e73')
    svg.append('</g></svg>')
    return '\n'.join(svg)+'\n'


if __name__ == '__main__':
    with CHART.open('x') as f:
        f.write(draw())
