"""Render both full physical games for the third-ball memory exchange on 15745."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from . import tt286_expanded_flight_audit as audit
from . import tt361_exact_transfer as test
from .tt4_transfer_trial import _hash, _read, _write


def render():
    root=test.ROOT/"media";root.mkdir(exist_ok=True)
    records=_read(test.ROOT/"results.json")["cases"]
    result=next(r for r in records if r["id"]==15745 and r["source"]=="entry")
    if not result["actual_incoming_exact"] or not result["alternate_target"]["answered"]:
        raise ValueError("Expected exact return and powered answer")
    paths=[test.h.tape("ordinary-entry"),test.ROOT/"15745-from-entry.json.gz"]
    labels=["Before practice","Practiced memory from the same 2-return score"]
    with TemporaryDirectory() as t:
        movies=[]; receipts=[]
        for side,(f,title) in enumerate(zip(paths,labels,strict=True)):
            out=Path(t)/f"side-{side}"
            audit.movie(f,out,title,15745)
            row=_read(out.with_suffix(".json"))
            if row["source_sha256"]!=_hash(f) or row["summary"]["legal"]!=2+side:
                raise ValueError("Native replay changed the earned score")
            movies.append(out.with_suffix(".mp4"));receipts.append(row)
        out=root/"15745-same-ball.mp4"
        run(["ffmpeg","-nostdin","-v","error","-y","-i",str(movies[0]),"-i",str(movies[1]),
             "-filter_complex","[0:v]scale=864:-2[l];[1:v]scale=864:-2[r];[l][r]hstack=inputs=2:shortest=0[v]",
             "-map","[v]","-c:v","libx264","-pix_fmt","yuv420p","-crf","19","-threads","2",
             "-movflags","+faststart",str(out)],check=True)
        _write(root/"15745-comparison.json",dict(result=result,panes=receipts,video_sha256=_hash(out),
               display="Both native games from the original launch at 30 fps. The shorter pane holds on its final frame."))


if __name__=="__main__":
    render()
