"""CL1959. Compare separation rise, absolute peak and moving-face gap."""
import json
import gzip
from time import process_time
import numpy as np

from . import field_court as c, field_drops as d, soft_contact_train as t


def height(lane, row, number):
    z = lane[:row["end"]].reshape(-1,26)
    ids = np.flatnonzero(z[:,c.CLOSING]>0)
    if number>=len(ids):
        return None
    i = ids[number]
    end = ids[number+1] if len(ids)>number+1 else next(iter(np.flatnonzero(z[:,c.LIVE]==0)),len(z)-1)
    flight = z[i+1:end+1]
    start = z[i,14]
    peak = flight[:,c.FREE_Z].max(initial=start)
    # Auxiliary gap over the center of the moving face, no contact inference.
    clear = (flight[:,c.FREE_Z]-flight[:,8]-.026).max(initial=0.)
    return dict(speed=z[i,c.LIFT]*1000, start=start*1000, peak=peak*1000,
                rise=(peak-start)*1000, clear=clear*1000)


def witness(ax, data, role, row, color):
    points = data.reshape(-1,26)
    time = points[:,c.TIME]
    ax[0].plot(time,1000*points[:,14],c=color,lw=1.8,label=role)
    ax[0].plot(time,1000*(points[:,8]+.026),c=color,lw=1,ls="--")
    ids = np.flatnonzero(points[:,c.CLOSING]>0)
    ax[0].scatter(time[ids],1000*points[ids,14],c=color,s=22,zorder=10,edgecolor="white",lw=.5)
    u = np.asarray(row["command"])[:,2]
    ax[1].step(np.arange(len(u))/30,u,where="post",color=color,lw=1.8)
    ax[1].plot(time,points[:,3],color=color,lw=1,ls="--")


def main():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,
                         "axes.labelcolor":"#394960","font.size":9,"svg.hashsalt":"CL1959",
                         "xtick.color":"#556474","ytick.color":"#556474","svg.fonttype":"none"})
    start = process_time()
    cases = [("camera","mjpg_desk_195811_base",195811,48,9,"Paired JPEG cameras · drop 9",.94),
             ("results","desk",195950,512,265,"Delayed side camera · drop 265",1.35)]
    fig, axes = plt.subplots(2,2,figsize=(11,5.6),sharex="col",height_ratios=[1.4,1.])
    fig.subplots_adjust(left=.085,right=.97,bottom=.16,top=.74,hspace=.24,wspace=.18)
    fig.text(.05,.932,"Where the extra rise came from",fontsize=18,weight="bold",color="#18263c")
    fig.text(.05,.873,"Selected simulated returns. Dots mark accepted contacts. The camera and arm respond to each issued movement.",
             fontsize=10,color="#526071")
    all_gains = []
    for col,(file,key,seed,n,example,title,limit) in enumerate(cases):
        rows = json.loads(gzip.decompress((t.ROOT/f"{file}.json.gz").read_bytes()))["rows"][key]
        x = d.draw(np.random.default_rng(seed),n,60,"desk")
        ax = axes[:,col]
        ax[0].set_title(title,loc="left",weight="bold",color="#18263c",pad=8)
        ax[0].set_xlim(.20,limit)
        ax[0].set_ylim(0,160)
        ax[1].set_ylim(-36,36)
        for a in ax:
            a.grid(axis="y",color="#dfe4ea")
            a.tick_params(length=0,pad=4)
        ax[1].set_xlabel("Seconds from release")
        for j,(prior,full) in enumerate(zip(rows["desk"],rows["full"])):
            if full["power"]<=prior["power"]:
                continue
            u = np.array([prior["command"],full["command"]])
            trajectory = c.Court(x.params[[j,j]]).advance(u,dense=True)
            for k,row in enumerate((prior,full)):
                np.testing.assert_array_equal(c.contacts(trajectory[k]),row["hits"])
                if j==example:
                    witness(ax,trajectory[k],("Desk","Full")[k],row,("#b65b38","#007a76")[k])
            if j==example:
                first = int(np.flatnonzero(np.any(u[0]!=u[1],axis=1))[0])
                for a in ax:
                    a.axvline(first/30,color="#68758c",lw=1,ls=":")
            for number in range(prior["power"]+1,full["power"]+1):
                one = height(trajectory[0],prior,number)
                two = height(trajectory[1],full,number)
                all_gains.append(dict(group=key,drop=j,number=number,desk=one,full=two))
    axes[0,0].set_ylabel("Height from Ready (mm)")
    axes[1,0].set_ylabel("Elbow (counts)")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.962,.982),frameon=False,ncol=2)
    fig.text(.05,.038,"Solid lines show ball center and issued elbow. Dashed lines show face center + 26 mm and measured elbow. The vertical mark is the first command change between policies.",fontsize=8,color="#526071")
    with (t.ROOT/"heights.svg").open("xb") as out:
        fig.savefig(out,format="svg",metadata={"Date":None})
    with (t.ROOT/"heights.json").open("x") as out:
        json.dump(dict(cpu=process_time()-start,gains=all_gains),out,allow_nan=False,indent=2)


if __name__=="__main__":
    main()
