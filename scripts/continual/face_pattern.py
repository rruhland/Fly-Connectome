"""Generate the CL484 print-at-actual-size stationary survey card."""
from math import cos, sin, pi
from pathlib import Path
import subprocess

ROOT = Path('artifacts/cl484_metric_face')


def render():
    xml = ['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
           '<rect width="210" height="297" fill="white"/>',
           '<g font-family="DejaVu Sans" fill="#132c3e">']
    def label(x, y, value, size=3.6, bold=False, anchor='start', color='#132c3e'):
        xml.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
                   f'text-anchor="{anchor}" fill="{color}">{value}</text>')

    label(18, 20, 'SO-101     /     CAMERA CHECK                                  CL484     •     A4', 3.8, True, color='#006460')
    label(18, 35, 'Stationary racket survey', 8.4, True)
    label(18, 46, 'Print at 100% on A4. Disable scaling. Verify the 100 mm line with a ruler.')
    label(18, 52, 'Use the eight black dot centers in numbered order in both camera views.')
    xml.append('<circle cx="105" cy="126" r="60" stroke="#97a4ac" fill="none" stroke-width=".24" stroke-dasharray="1 1.6"/>')
    for i in range(8):
        x, y = sin(i*pi/4), -cos(i*pi/4)
        xml.append(f'<circle cx="{105+50*x:.6f}" cy="{126+50*y:.6f}" r="3.5" fill="black"/>')
        label(105+39*x, 127.5+39*y, i+1, 4.4, True, 'middle')
    label(105, 124, 'SO-101', 5.2, True, 'middle', '#006460')
    label(105, 131, 'STATIONARY ONLY', 3., False, 'middle')
    xml.append('<path d="M55 202 H155 M55 199 V205 M155 199 V205" stroke="#132c3e" fill="none" stroke-width=".34"/>')
    label(105, 199, '100 mm', 3.4, True, 'middle')
    label(18, 222, 'Keep the arm unpowered and supported', 4.6, True)
    label(18, 232, 'After permission for a physical check, cut along the dashed line. Place the')
    label(18, 238, 'pattern flat against the stationary face. Both views must show all eight dots.')
    label(18, 244, 'If the paper curls, shifts or overhangs the face, discard the measurement.')
    label(18, 256, 'Remove the paper before any movement or ball release. The result cannot')
    label(18, 262, 'verify the camera frames relative to gravity or clear the arm for motion.')
    label(18, 281, 'FLY-CONNECTOME     /     OFFLINE MEASUREMENT', 3.1, True, color='#006460')
    xml.append('</g></svg>')
    path = ROOT/'pattern.svg'
    path.write_text('\n'.join(xml)+'\n')
    subprocess.run(['inkscape', str(path), '--export-type=pdf', '--export-text-to-path',
                    '--export-filename='+str(path.with_suffix('.pdf'))], check=True)


if __name__=='__main__':
    render()
