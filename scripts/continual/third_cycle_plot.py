"""CL1911. Paired changes in powered run length and robust triples."""
import gzip
import json
from time import process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .third_cycle_pick import ROOT


def main():
    rows = json.loads(gzip.decompress((ROOT/"distilled_scores.json.gz").read_bytes()))["rows"]
    data = {(r["i"], r["panel"]):r for r in rows}
    fig, ax = plt.subplots(figsize=(11.5, 4.15))
    fig.subplots_adjust(left=.15, right=.985, top=.76, bottom=.24)
    fig.text(.025, .885, "A third lift on one ball can cost the second on another", fontsize=18, weight="bold")
    fig.text(.025, .805, "Change in consecutive powers after adding the learned recovery.  Each column repeats a release under two impact laws.", fontsize=11)
    ax.axis("off")
    ax.set_xlim(-.1, 25.95)
    ax.set_ylim(-.52, 2.84)
    palette = {-1:"#ae432c", 0:"#e9edf0", 1:"#207985", 2:"#144857"}
    for j, (law, title) in enumerate((("speed", "Speed damping"), ("constant", "Constant"))):
        ax.text(-.26, j+.5, title, ha="right", va="center", fontsize=11, weight="bold")
        for i in range(24):
            group, slot = divmod(i, 6)
            x = group*6.65+slot
            row = data[i, law]
            delta = row["mixed"]["n"]-row["base"]["n"]
            ax.add_patch(Rectangle((x+.015, j+.015), .97, .97, color=palette[delta], lw=0))
            label = "+"+str(delta) if delta > 0 else str(delta)
            ax.text(x+.5, j+.51, label, ha="center", va="center", weight="bold",
                    color="white" if delta else "#697684", fontsize=11)
            if row["mixed"]["floor"] >= 3:
                ax.plot(x+.5, j+.18, "o", color="#ffe18b", markersize=4)
            if j == 0:
                ax.text(x+.5, -.19, str(i+1).zfill(2), ha="center", va="center", fontsize=9)
                if slot == 0:
                    ax.text(x+3, 2.48, f"Setup {group+1}", weight="bold", ha="center", fontsize=11)
                    ax.add_patch(Rectangle((x+4, 2.07), 2, .10, color="#26394c", lw=0))
    fig.text(.025, .12, "The bar marks the two later releases per setup.  A gold dot marks three powers on all 13 timing shifts.", fontsize=10.5)
    fig.text(.025, .054, "CL1911 mixed practice vs CL1908 rehearsal on CL1902 camera histories.  Columns 01–24 correspond to 190201–190224.", fontsize=9.5, color="#475864")
    fig.savefig(ROOT/"trade.png", dpi=145)
    print("CPU", process_time())


if __name__ == "__main__":
    main()
