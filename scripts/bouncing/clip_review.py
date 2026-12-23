"""Make a self-contained local replay from recorded Ready clips and matching logs."""
import argparse
import json
from pathlib import Path

from scripts.continual.bounce_clip import review_clip


def report(paths,output,*,compare_reactive8=False):
    from .practice import CL694,Replay
    model = CL694()
    clips = []
    if compare_reactive8:
        from .reactive8_audit import overlays
        comparison = overlays(model,paths)
    for path in paths:
        record = json.loads((path.parent.parent/"drops"/(path.stem+".json")).read_bytes())
        arm = Replay(model,record).drop.player.arm
        clip = review_clip(path,record,arm)
        if compare_reactive8:
            clip.update(comparison[path.stem])
        clips.append(clip)
    if not clips:
        raise ValueError("No drop clips selected")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    data = json.dumps(clips,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(page.replace("/*CLIPS*/[]",data),encoding="utf8")
    print(len(clips),"clips at",output.resolve())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips",type=Path,nargs="*",help="ZIP files, defaults to the two newest")
    parser.add_argument("--out",type=Path,default=Path("runs/ready/clips/review.html"))
    parser.add_argument("--compare-reactive8",action="store_true",
                        help="Overlay modeled Reactive 8 motion on Reactive 7 footage")
    args = parser.parse_args()
    report(args.clips or sorted(Path("runs/ready/clips").glob("*.zip"))[-2:],args.out,
           compare_reactive8=args.compare_reactive8)
