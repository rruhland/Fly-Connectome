"""Selected CL1940 cues beside their all-panel cost, from retained grades."""
import json
from .posture_reserve_score import REPORT, ROOT

ROLES = ('base', 'late', 'receipt', 'neutral', 'minus', 'plus', 'learned', 'no_elbow')
LABELS = ('Original', 'At cue', 'At receipt', 'Centered', 'Left', 'Right', 'Predicted', 'No elbow')
COLOR = ('#DDE4EB', '#E8AE50', '#ACDDCF', '#007267')


def chart(report):
    items = report['active']
    top = 185
    height = top+len(items)*39+116
    buf = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}">',
           '<title>Low-ball contacts and returns under eight preparations</title>',
           '<rect width="100%" height="100%" rx="12" fill="#F8FAFC"/>',
           '<g font-family="DejaVu Sans,sans-serif" font-size="14" fill="#142D40">']

    def text(x, y, label, size=14, weight=400, anchor='middle'):
        buf.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{label}</text>')

    def swatch(x, y, kind, w=82):
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="25" rx="5" fill="{COLOR[kind]}"/>')

    text(32, 45, 'Can the arm reach the low return?', 27, 700, 'start')
    text(32, 76, 'Each row is one matched CL914 follow-up. The final totals include all 113, including ordinary returns.',
         16, 400, 'start')
    text(32, 128, 'Start / leg', 14, 600, 'start')
    text(155, 128, 'Side', 14, 600)
    for j, label in enumerate(LABELS):
        text(257+108*j, 128, label, 14, 600)
    for i, row in enumerate(items):
        y = top+39*i
        text(32, y, f"{row['i']} / {row['j']}", 15, 500, 'start')
        text(155, y, 'Left' if row['role'] == 'minus' else 'Right')
        for j, role in enumerate(ROLES):
            awards, hit = row['grades'][role]
            kind = 3 if all(awards) else 2 if awards[0] else int(hit)
            swatch(216+108*j, y-18, kind)
    y = top+39*len(items)+10
    text(32, y, 'All legal / 113', 15, 700, 'start')
    for j, role in enumerate(ROLES):
        text(257+108*j, y, report['results'][role]['legal'][0], 17, 700)
    for i, (x, label) in enumerate(((32, 'No contact'), (218, 'Touch only'), (423, 'Legal at nominal height'),
                                    (727, 'Legal at all three heights'))):
        swatch(x, y+39, i, 30)
        text(x+42, y+57, label, 14, 400, 'start')
    buf.append('</g></svg>')
    return '\n'.join(buf)+'\n'


if __name__ == '__main__':
    (ROOT/'contacts.svg').write_text(chart(json.loads(REPORT.read_bytes())))
