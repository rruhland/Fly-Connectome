"""Visual audit of the two outcomes prompting the CL1875 diagnostic."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .flight_support import RESULT, ROOT, pair


def render():
    rows = pair.read(RESULT)["rows"]
    ink, muted, pale, green, rust = "#122e40","#4f6475","#dce6eb","#007265","#ae482b"
    plt.rcParams.update({"text.color":ink,"axes.labelcolor":muted,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"font.size":10,
                         "axes.edgecolor":pale,"xtick.color":muted,"ytick.color":muted})
    fig,axs = plt.subplots(2,2,figsize=(11,6.8),dpi=144,sharex=True)
    fig.subplots_adjust(top=.76,left=.11,right=.965,bottom=.15,hspace=.24,wspace=.16)
    fig.text(.04,.935,"Soft contacts can hide a continuing rally",fontsize=18,weight="bold")
    fig.text(.04,.88,"Two simulated releases on the same setup. Each reached six rises above 45 mm with combined feedback.",fontsize=11)
    for col,seed in enumerate((187217,187218)):
        r = next(x for x in rows if x["seed"]==seed)
        a,b = axs[:,col]
        n = r["join"]["nominal"]
        a.set_title(f"Drop {seed}    ·    {n['primary']} consecutive     /     {n['all']} active",fontsize=12,
                    weight="bold",loc="left",pad=12)
        for ax,y,label,limit in ((a,45,"Rise (mm)",125),(b,50,"Blade speed (mm/s)",260)):
            if col==0:
                ax.set_ylabel(label,labelpad=10)
            ax.axhline(y,color=rust,ls="--",lw=1)
            ax.tick_params(length=0,pad=5)
            ax.set_ylim((-7 if ax is b else 0),limit)
            ax.set_xlim(.72,6.29)
            ax.set_xticks(range(1,7))
            ax.grid(axis="y",color=pale,lw=.7)
            ax.set_axisbelow(True)
        for role,color,symbol,label in (("still","#8898a5","s","Held still"),
                                        ("landing","#4065a7","^","Landing"),
                                        ("join",green,"o","Combined")):
            t = np.array(r[role]["tape"])[1:1+r[role]["nominal"]["rises"]]
            for ax,k in ((a,1),(b,0)):
                ax.plot(np.arange(1,len(t)+1),1000*t[:,k],color=color,marker=symbol,
                        lw=2.4 if role=="join" else 1.6,label=label)
        t = np.array(r["join"]["tape"])[1:7]
        j, = np.flatnonzero(t[:,0]<=.05)
        b.scatter([j+1],[1000*t[j,0]],edgecolor="white",color=rust,zorder=6,s=70)
        b.annotate(f"{t[j,0]*1000:.0f}",(j+1,1000*t[j,0]),xytext=(9,3),textcoords="offset points",
                   color=rust,weight="bold")
        b.set_xlabel("Contact after initial bounce")
    fig.legend(*axs[0,0].get_legend_handles_labels(),frameon=False,loc="lower left",bbox_to_anchor=(.035,.008),ncol=3)
    fig.text(.51,.039,"Dashed lines mark 45 mm rise and 50 mm/s blade speed.",fontsize=9,color=muted)
    fig.savefig(ROOT/"continuation.png")
    plt.close(fig)


if __name__=="__main__":
    render()
