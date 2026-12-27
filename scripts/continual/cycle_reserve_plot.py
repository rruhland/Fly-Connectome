"""CL1798. Compare travel at successive powered lifts and the next blade velocity."""
import gzip
import json

from .cycle_reserve import ROOT


def main():
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    rows = [r for panel in data["panels"].values() for r in panel["rows"] if r["powers"] == 3]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 540" width="980" height="540">',
             '<title>Available shoulder and elbow travel on eight three-lift runs</title>',
             '<rect width="980" height="540" fill="#f7fafc"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#17324a">']

    def label(x, y, content, size=15, weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}">{content}</text>')

    label(34, 42, "Less shoulder and elbow travel remained at each hit", 27, 700)
    label(34, 72, "Counts to the lower bound on the last command before contact. Each bar represents one joint.")
    label(34, 111, "Attempt", 15, 700)
    for j in range(3):
        label(166+200*j, 111, ("First", "Second", "Third")[j]+" lift", 15, 700)
    label(766, 111, "Next contact", 15, 700)
    for i, r in enumerate(rows):
        y = 135+43*i
        if i in (3, 6):
            parts.append(f'<path d="M34 {y-12}H945" stroke="#bbcbd9"/>')
        label(34, y+11, r["seed"], 16, 600)
        for j in range(3):
            x = 166+j*200
            for k, color in enumerate(("#157479", "#684693")):
                n = r["contacts"][j]["state"]["room"][k]
                top = y-5+12*k
                parts.append(f'<rect x="{x}" y="{top}" width="{2.2*n}" height="8" fill="{color}"/>')
                label(x+2.2*n+6, top+8, n, 12)
        next_hit = r["contacts"][3] if len(r["contacts"]) > 3 else None
        label(766, y+11, f'{1000*next_hit["speed"]:.0f} mm/s' if next_hit else "No contact", 16)
    for x, color, axis in ((34, "#157479", "Shoulder"), (176, "#684693", "Elbow")):
        parts.append(f'<rect x="{x}" y="490" width="22" height="11" fill="{color}"/>')
        label(x+32, 501, axis)
    label(324, 501, "Negative blade speeds mean the paddle was moving down.")
    label(34, 526, "The first three drops share one setup. Each of the remaining five came from a different setup.", 14)
    parts.append("</g></svg>")
    with (ROOT/"travel.svg").open("x") as out:
        out.write("\n".join(parts)+"\n")


if __name__ == "__main__":
    main()
