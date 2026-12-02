"""Plot the actual ball paths of separately replayed legal-return conversions."""

from contextlib import closing

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from . import tt275_wing_exposure as course
from .tt19_view_full_game import digest_json
from .tt31_ready import centered
from .tt4_transfer_trial import _read


def path(doc, index):
    row, card = doc["rows"][index], doc["cards"][index]
    with centered(doc["ready"]), closing(course.FAR.arena()) as arena:
        arena.launch(row["shot"], card=card)
        arena.partner.reset(seed=card["seed"])
        post_hit = next(e["time"] for e in row["events"] if e["kind"] == "contact" and e.get("side") == 1)
        positions = []
        for action in row["actions"]:
            arena.exchange(action, np.zeros(5))
            if arena.data.time >= post_hit:
                positions.append(arena.ball.copy())
        if digest_json(arena.events) != digest_json(row["events"]):
            raise ValueError("Ball path differs from archived scored game")
    return np.stack(positions)


def main():
    roles = ["before", "after"]
    docs = [_read(course.ROOT / f"{role}-probe.json.gz") for role in roles]
    colors = ["#b84b39", "#157562"]
    proofs = _read(course.ROOT / "witnesses.json")["checked"]
    improved = [p for p in proofs if p["role"] == "after-probe" and p["outcome"] == "0_to_1"]
    fig, axes = plt.subplots(1, len(improved), figsize=(8.5, 4.8), layout="constrained", squeeze=False)
    for ax, proof in zip(axes[0], improved, strict=True):
        index = docs[0]["cards"].index(proof["card"])
        ax.add_patch(Rectangle((-.7625, -1.37), 1.525, 2.74, facecolor="#eaf0f3", edgecolor="#87979e"))
        ax.plot([-.7625, .7625], [0, 0], color="#546977", lw=2)
        for doc, role, color in zip(docs, roles, colors, strict=True):
            pts = path(doc, index)
            ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2, label=f"{role.capitalize()} practice")
            ax.scatter(pts[-1, 0], pts[-1, 1], color=color, marker="x" if role=="before" else "o", s=48)
        ax.set(title=f"{proof['side'].capitalize()} wing  ·  release {proof['card']['id']}",
               xlabel="Lateral position (m)", aspect="equal", xlim=(-2.02,1.9), ylim=(-1.72,1.55))
        ax.spines[["top","right"]].set_visible(False)
    axes[0][0].set_ylabel("Depth from net (m)")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Where the ball went after the same incoming shot", fontsize=14)
    fig.savefig(course.ROOT/"wing-returns.png", dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
