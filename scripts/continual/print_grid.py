"""Render an actual-size printable CL557 calibration pattern with a length check."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from .grid_pose import ROOT,template


def document():
    contents = template().split('>',1)[1].split('</svg>')[0]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">
<rect width="210" height="297" fill="white"/>
<g font-family="DejaVu Sans" fill="#142836">
<text x="24" y="25" font-size="3.2" font-weight="bold" letter-spacing=".55">SO-101    /    STATIONARY CAMERA CHECK    /    CL557</text>
<text x="24" y="40" font-size="8.4" font-weight="bold">Paddle plane reference</text>
<text x="24" y="51" font-size="3.7">Print at actual size (100%). Disable scaling and check the line below.</text>
<path d="M55 65h100 M55 63v4 M155 63v4" fill="none" stroke="#142836" stroke-width=".3"/>
<text x="105" y="72" text-anchor="middle" font-size="3.4">100 mm</text>
</g>
<g transform="translate(55 90)">
<path d="M-5 0h4 M0 -5v4 M101 0h4 M100 -5v4 M-5 100h4 M0 101v4 M101 100h4 M100 101v4"
stroke="black" stroke-width=".25"/>
{contents}</g>
<g font-family="DejaVu Sans" fill="#142836">
<text x="24" y="211" font-weight="bold" font-size="4.6">For a supported, unpowered surface only</text>
<text x="24" y="221" font-size="3.6">Verify 88 mm between the outer dot centers in each direction.</text>
<text x="24" y="228" font-size="3.6">The spacing is 11 mm. Each dot is 6 mm across. Trim at the corner marks.</text>
<text x="24" y="235" font-size="3.6">Use a flat, matte surface. Reject any curling, movement or incomplete view.</text>
<text x="24" y="247" font-size="3.6">Remove before motion. This pattern cannot verify safe attachment,</text>
<text x="24" y="254" font-size="3.6">camera registration or a safe operating area. Tested in simulation only.</text>
</g>
</svg>'''


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        svg = Path(folder)/'page.svg'
        svg.write_text(document())
        subprocess.run(['inkscape',str(svg),'--export-filename='+str((ROOT/'paddle-plane.pdf').resolve())],
                       check=True)
