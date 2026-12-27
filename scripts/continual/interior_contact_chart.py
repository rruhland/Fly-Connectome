"""CL1905. Timing evidence from the physical opponent forks."""
from . import interior_contact_pan as pan, interior_contact_exchange as game
from .interior_contact_exchange import clock, ROOT, read


def timeline():
    active = read(game.OUT)['rows']
    for index, row in enumerate(read(pan.OUT)['rows']):
        original, other = active[2*index:2*index+2]
        assert original['i'] == other['i'] == row['i']
        v = next(r for r in read(clock.OUT)['rows'] if r['i'] == row['i'])
        start = v['times']['start']
        unequal = next(start+j for j, (a, b) in enumerate(zip(original['seen'], other['seen'])) if a != b)
        assert unequal > v['latest']
        yield row['i'], row['dense'][-1]['read'], v['times']['credit'], unequal, v['times']['inward']


def render():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 310" '
           'font-family="system-ui,sans-serif" fill="#1b3443">',
           '<title>The two physical returns looked identical at the last reliable choice</title>',
           '<rect width="850" height="310" fill="#f4f8fa"/>']

    def text(x, y, s, size=14, color='#1b3443'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{s}</text>')

    text(28, 39, 'The first visible difference came too late to choose these saves', 23)
    text(28, 68, 'Public arm and ball readings were identical before the two simulated replies diverged.')
    for x, title, color in ((30, 'Last 21-height pass', '#147063'), (280, 'Previous award', '#545977'),
                            (519, 'First different observation', '#a5441b')):
        text(x, 103, title, 16, color)
    for k, (i, at, credit, unequal, _) in enumerate(timeline()):
        y = 143+k*51
        text(30, y+5, f'Start {i}')
        end = 134+20*(unequal-at)
        svg.append(f'<path d="M134 {y}H{end}" stroke="#b2c4cc" stroke-width="4"/>')
        for j, color in ((at, '#147063'), (credit, '#545977'), (unequal, '#a5441b')):
            x = 134+20*(j-at)
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
            text(x-13, y-11, j, 13, color)
        text(end+19, y+5, f'{unequal-at} reads  /  {round((unequal-at)*1000/60)} ms')
    text(30, 290, 'Labels give zero-based reads within each point. Timing is specific to the tested movements.', 13)
    return '\n'.join([*svg, '</svg>', ''])


if __name__ == '__main__':
    with (ROOT/'timing.svg').open('x') as f:
        f.write(render())
    print(list(timeline()))
