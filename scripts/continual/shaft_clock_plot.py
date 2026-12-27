"""CL1904. Compare timing estimates and forecast errors across matched releases."""
import json
import numpy as np
from .shaft_clock_score import ROOT, SUMMARY


def main():
    import matplotlib.pyplot as plt
    report = json.loads(SUMMARY.read_bytes())
    follow = json.loads((ROOT/"lesson.json").read_bytes())
    navy = "#172c43"
    gray = "#7892a9"
    teal = "#08776f"
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    fig.subplots_adjust(left=.16,right=.94,bottom=.22,top=.72,wspace=.82)
    labels = ["40 ms assumed","55 ms assumed","Vertical history","Horizontal history","Horizontal now"]
    data = report["fresh"]["all"]["later"]["rules"]
    first = [data[k]["mae_ms"] for k in ("40","55","vertical","carry","current")]
    second = [follow["fresh"]["stats"]["later"][k]["mae"]
              for k in ("original","current","fixed","frozen","carry")]
    other = ["Original forecast","Horizontal now","Lessons alone","First lesson + now","All lessons + now"]
    for i, (ax, names, values) in enumerate(zip(axes,(labels,other),(first,second),strict=True)):
        ax.barh(np.arange(5),values,height=.55,color=[gray]*4+[teal])
        ax.set_yticks(range(5), names)
        ax.set_xlim(0,max(values)*1.18)
        ax.invert_yaxis()
        for j,v in enumerate(values):
            ax.text(v+.4,j,f"{v:.1f}",ha="left",va="center",fontsize=10,color=navy)
        ax.set_title(("Image age   ·   38 observations","Next contact   ·   32 later forecasts")[i],
                     fontsize=11,color=navy,weight="bold",loc="left",pad=10)
        ax.grid(axis="x",color="#edf1f2")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=navy)
        ax.set_axisbelow(True)
    fig.text(.035,.90,"Better timing of the image and the next strike require different evidence",
             size=14,color=navy,weight="bold")
    fig.text(.035,.815,"Mean absolute error in milliseconds. Each readable release contributes two simulated histories.",
             size=10,color=navy)
    fig.text(.035,.07,"CL1904    •    Four setups with a camera delay change and return. Forecast correction was tested after seeing the timing results.",
             size=9,color=navy)
    fig.savefig(ROOT/"errors.png",dpi=155)


if __name__ == "__main__":
    main()
