"""CL1900. Departure velocity at all 21 incoming height changes."""
from .drive_stagger_transfer import read, OUT, policy


def render(record):
    row, = [r for r in record['rows'] if r['dist'] == 0.]
    assert len(record['heights']) == 21
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 430" '
           'font-family="system-ui,sans-serif" fill="#183042">',
           '<title>Only the unrounded stroke at the original height landed legally</title>',
           '<rect width="850" height="430" fill="#f7fafc"/>']

    def label(x, y, s, size=14, color='#183042', anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')

    label(32, 36, 'One legal return in 42 checks on the same incoming shot', 24)
    label(32, 65, 'Start 20, follow-up 2   /   Native ball speed after contact, m/s', 16)
    for panel, title in enumerate(('Continuous commands', 'Rounded commands')):
        x0 = 68+414*panel
        label(x0, 103, title, 16)
        for tick in (-2, 0, 2, 4):
            y = 271-30*tick
            label(x0-12, y+5, str(tick), anchor='end')
            color = '#9baab2' if tick == 0 else '#d8e2ea'
            svg.append(f'<path d="M{x0} {y}h330" stroke="{color}"/>')
        for k in range(0, 21, 5):
            label(x0+k*16.5, 393, f'{(k-10)/10:g}', anchor='middle')
        for axis, color in ((3, '#156394'), (4, '#b24b20')):
            for k, r in enumerate(row['departures'][21*panel:21*panel+21]):
                x = x0+16.5*k
                y = 271-30*r[1][axis]
                svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3.8" fill="{color}"/>')
                if row['wins'][21*panel+k][1]:
                    svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="8" fill="none" stroke="#00804f" stroke-width="2"/>')
    label(425, 420, 'Change in incoming ball height before the bounce, mm', anchor='middle')
    label(570, 65, 'Forward', color='#156394')
    label(648, 65, 'Vertical', color='#b24b20')
    label(718, 65, '○  Legal', color='#00804f')
    return '\n'.join([*svg, '</svg>', ''])


if __name__ == '__main__':
    with (policy.ROOT/'exit.svg').open('x') as f:
        f.write(render(read(OUT)))
