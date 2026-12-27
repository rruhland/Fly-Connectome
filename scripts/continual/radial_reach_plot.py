"""Render the exact paired grades across the six changed movements."""
from .radial_reach_drive import OUT, ROOT, HEIGHTS, read


def render(rows):
    g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 976 448" width="976" height="448">',
         '<title>Wrist movement and legal replies at nine incoming ball heights</title>',
         '<rect width="976" height="448" fill="#f6f8fb"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#17334b">']

    def label(x, y, text, size=14, weight=400):
        g.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>')

    label(24, 38, 'When the wrist came back through the contact', 25, 700)
    label(24, 68, 'Six changes among 228 historical follow-ups. Each square is one rounded reissue from −1 to +1 mm.', 16)
    label(24, 111, 'Game / leg', 15, 700)
    for x, title in zip((161, 362, 563, 764), ('Original', 'Extension', 'No added speed', 'Added speed')):
        label(x, 111, title, 15, 700)
    order = sorted(range(9), key=HEIGHTS.__getitem__)
    for j, row in enumerate(rows):
        y = 128+42*j
        label(24, y+16, f"{row['key']} / {row['j']}", 15)
        for x, k in zip((161, 362, 563, 764), ('base', 'original', 'still', 'carry')):
            for a, h in enumerate(order):
                color = '#037565' if row['wins'][h][row['index'][k]] else '#d8e1ea'
                edge = 'stroke="#162e42" stroke-width="2"' if h == 0 else ''
                g.append(f'<rect x="{x+a*20}" y="{y}" width="17" height="20" rx="2" fill="{color}" {edge}/>')
    label(24, 398, 'Teal means legal. The outline marks nominal height. Final two columns use the same stronger roll correction.', 15)
    label(24, 425, 'All three saves in the final column also passed 41 heights at both command resolutions.', 15, 700)
    return '\n'.join([*g, '</g></svg>', ''])


if __name__ == '__main__':
    changed = [r for r in read(OUT)['rows'] if r['index']['carry']]
    assert len(changed) == 6
    with (ROOT/'returns.svg').open('x') as f:
        f.write(render(changed))
