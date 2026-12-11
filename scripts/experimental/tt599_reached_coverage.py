"""Test whether new return failures concentrate by incoming flight or by the preceding movement."""
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import tt571_reference_survey as reference, tt595_live_course as live
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt599_reached_coverage")


def observations(path):
    z = _read(path)
    if not z["complete"] or z["points"][-1]["reason"] != "arm_fault":
        raise ValueError("Need naturally finished streak")
    results = []
    for pt in z["points"]:
        delivery = [d for d in pt["placements"]["delivered"] if d["near_bounce"] is not None]
        public = rally_outcomes(pt["events"])
        for j, (d, credit) in enumerate(zip(delivery, public, strict=True)):
            bounce = d["near_bounce"]
            if credit["reward"] is None:
                raise ValueError("Unresolved actual offer")
            ball = [*bounce["ball"][:2], *bounce["velocity"]]
            prev = delivery[j-1]["near_contact"] if j else None
            previous = ([*prev["ball"], bounce["time"]-prev["time"]] if prev else [0., 0., 0., 0.])
            # Use only controls strictly before the opponent's actual contact.
            # This is a prior arm movement summary, never the response to this returned ball.
            t = d["far_contact"]["step"]
            u = np.asarray(pt["actions"][max(0,t-8):t])
            body = [*previous, *u.mean(axis=0)[:5], *u[-1,:5]]
            results.append(dict(parent=z["points"][0]["card"]["id"], ordinal=len(results),
                x=ball[0], y=ball[1], ball=ball, prev=body, opening=not j, miss=not credit["legal"],
                answered=credit["powered"], width=z["points"][0]["card"]["exposure"]))
    if sum(not r["miss"] for r in results) != z["returns"] or sum(r["miss"] for r in results) != 1:
        raise ValueError("Scored errors differ from native full-streak accounting")
    return results


def run():
    ROOT.mkdir(exist_ok=True)
    training = []
    manifest = {}
    for _, directory, prefix, role in reference.PANELS:
        training.extend(Path("artifacts") / directory / f"{prefix}-{i:02d}-{role}.json.gz" for i in range(24))
    training.extend(Path("artifacts/tt573_new_motor_effects/whole") / f"fresh-{i:02d}-tt553.json.gz" for i in range(24))
    hold = [live.destination("live", i, "stock") for i in range(live.PRACTICE,live.N)]
    sets = []
    for files in (training,hold):
        data = []
        for p in files:
            manifest[str(p)] = _hash(p)
            data.extend(observations(p))
        sets.append(data)
    train, test = sets
    if {r["parent"] for r in train} & {r["parent"] for r in test}:
        raise ValueError("Parent game appears in both fit and evaluation")
    labels, truth = [np.asarray([int(r["miss"]) for r in d]) for d in sets]
    p = float(np.mean(labels))
    predictions = {"constant": np.full(len(test),p)}
    for fields in (("ball",), ("ball", "prev")):
        def vect(d):
            return [[float(r["opening"]), *(v for k in fields for v in r[k])] for r in d]
        model = HistGradientBoostingClassifier(max_iter=80, l2_regularization=3., max_leaf_nodes=7,
                                               min_samples_leaf=28,random_state=599)
        model.fit(vect(train),labels)
        predictions["+".join(fields)] = model.predict_proba(vect(test))[:,1]
    metric = {}
    for k,v in predictions.items():
        metric[k] = dict(brier=float(np.mean((v-truth)**2)),auc=float(roc_auc_score(truth,v)))
        if k != "constant":
            rank = np.argsort(v)
            metric[k]["misses_per_risk_third"] = [[int(truth[g].sum()),len(g)] for g in np.array_split(rank,3)]
    ranges = {k: np.quantile([r[k] for r in train],[1/3,2/3]).tolist() for k in ("x","y")}
    spatial = {}
    for name, data in zip(("earlier","new"),sets,strict=True):
        good, total = np.zeros((3,3),int), np.zeros((3,3),int)
        for r in data:
            i,j = (int(np.searchsorted(ranges[k],r[k])) for k in ("x","y"))
            good[i,j] += not r["miss"]
            total[i,j] += 1
        spatial[name] = dict(paid=good.tolist(),opportunities=total.tolist(),
            opening_faults=sum(r["ordinal"]==0 and r["miss"] for r in data),
            total_faults=sum(r["miss"] for r in data),
            answered=sum(r["answered"] for r in data), legal=sum(not r["miss"] for r in data))
    # A game bootstrap cannot bound unseen misses when all 100 replies succeeded.
    # Summarize uncertainty also across the original independent game clusters.
    from scipy.stats import beta
    legal = spatial["new"]["legal"]
    answered = spatial["new"]["answered"]
    games = {}
    for r in test:
        games.setdefault(r["parent"],[]).append(r)
    exposed = [rows for rows in games.values() if any(not r["miss"] for r in rows)]
    clean = sum(all(r["answered"] for r in rows if not r["miss"]) for rows in exposed)
    if legal != answered or clean != len(exposed):
        raise ValueError("All-success exact interval was specific to this completed reference roster")
    uncertainty = dict(ball_success_two_sided95_if_independent=[float(beta.ppf(.025,legal,1)),1.],
        exposed_streaks=len(exposed), streaks_with_opponent_miss=len(exposed)-clean,
        missed_streak_rate_upper_two_sided95=float(beta.ppf(.975,1,clean)))
    result=dict(source=manifest,physically_measured_native_diagnostics=True,ranges=ranges,
                spatial=spatial, held_metrics=metric, held_opponent_uncertainty=uncertainty)
    _write(ROOT/"coverage.json", result)
    print(spatial, metric, uncertainty, flush=True)
    plot(ranges,spatial)


def plot(ranges,spatial):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(8.4,4.),sharex=True,sharey=True)
    for ax,(name,title) in zip(axes,(("earlier","Earlier 120 starts"),("new","New 24 starts")),strict=True):
        paid=np.asarray(spatial[name]["paid"]).T
        attempts=np.asarray(spatial[name]["opportunities"]).T
        z=paid/attempts
        ax.imshow(z,origin="lower",vmin=.55,vmax=1.,cmap="Blues",aspect="auto")
        for i,j in np.ndindex(z.shape):
            ax.text(j,i,f"{paid[i,j]} / {attempts[i,j]}",ha="center",va="center",
                    color="white" if z[i,j]>.79 else "#111")
        ax.set_title(title)
        ax.set_xlabel("Lateral bounce position (m)")
        ax.set_xticks([0,1,2],bounds(ranges["x"]))
        ax.set_yticks([0,1,2],bounds(ranges["y"]))
    axes[0].set_ylabel("Depth of bounce (m)")
    fig.suptitle("Legal arm returns / actual incoming balls",weight="bold")
    fig.text(.5,.05,"Bin boundaries fixed from the earlier cohort. All nine regions were reached in both cohorts.",
             ha="center",fontsize=9)
    fig.subplots_adjust(left=.18,right=.98,top=.80,bottom=.26,wspace=.17)
    fig.savefig(ROOT/"return-coverage.png",dpi=140)
    plt.close(fig)


def bounds(v):
    a,b=v
    return [f"< {a:.2f}",f"{a:.2f} to {b:.2f}",f"≥ {b:.2f}"]


if __name__=="__main__":
    run()
