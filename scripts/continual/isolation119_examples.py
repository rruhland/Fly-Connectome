"""Plot the actual decoded neighborhoods of selected simulated offers."""
from time import process_time
import json


from . import isolation119_contrast as contrast, isolation119_scenes as scenes
from .isolation119_trials import ROOT, source, wait

EXAMPLES = (("open", 0, "Free drop"), ("follow", 6, "Following fingers"),
            ("pinch", 0, "Held"), ("glove", 0, "Pale glove"),
            ("stem", 0, "Rear support"), ("stem", 2, "Thin support"))


def plot():
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    cv2.setNumThreads(1)
    start = process_time()
    chart = Image.new("RGB", (1280, 766), "#f6f5ee")
    draw = ImageDraw.Draw(chart)
    ink, muted = "#102935", "#536370"
    def label(x, y, s, size=16, fill=ink, anchor="mm"):
        draw.text((x, y), s, fill=fill, font=ImageFont.load_default(size=size), anchor=anchor)
    label(28, 36, "What the cameras saw at the reversal", 29, anchor="lm")
    label(28, 76, "Synthetic MJPG  /  ordinary height  /  all six passed the original impulse test",
          18, muted, "lm")
    for top, name in ((153, "Side"), (435, "Wrist")):
        label(26, top+48, name, 21, anchor="lm")
        label(26, top+75, "Earlier", 16, muted, "lm")
        label(26, top+187, name, 21, anchor="lm")
        label(26, top+214, "Near low", 16, muted, "lm")
    samples = []
    p, k, _, cfg = source.source(0, 0)
    for i, (scene, j, title) in enumerate(EXAMPLES):
        patches = []
        class Witness(contrast.Observer):
            @staticmethod
            def test(before, after, x, y, radius):
                # Show precisely the sampled field, scaled up for the plot.
                u, v = x+contrast._X*radius, y+contrast._Y*radius
                for im in (before, after):
                    raw = cv2.remap(im.bgr, u, v, cv2.INTER_LINEAR)
                    patches.append(Image.fromarray(raw[:, :, ::-1]).resize((176, 132)))
                return contrast.measure(before, after, x, y, radius)

        row = wait(p[j], k, scenes.Offer(j, 0, scene), cfg, scene in scenes.FREE, Witness)
        assert row["evidence"] and len(patches) == 4
        samples.append(dict(scene=scene, j=j, evidence=row["evidence"]))
        x = 140+i*187
        label(x+88, 125, title, 18)
        for idx, y in enumerate((153, 289, 435, 571)):
            chart.paste(patches[idx], (x, y))
        good = (scene in scenes.FREE) == bool(row["cue"])
        label(x+88, 732, "Cue" if row["cue"] else "Withheld", 19, "#176951" if good else "#b93f25")
    with (ROOT/"examples.png").open("xb") as f:
        chart.save(f, "PNG")
    with (ROOT/"examples.json").open("x") as f:
        json.dump(dict(samples=samples, cpu=process_time()-start), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    plot()
