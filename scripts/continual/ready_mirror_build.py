"""Build and verify an isolated, deterministic standard-library archive."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import subprocess
import sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from . import ready_mirror as core, ready_mirror_cli as cli, ready_mirror_report as report
from . import body_mirror_score as study

ROOT=Path("artifacts/cl2008_ready_mirror")
EXAMPLES=Path("artifacts/cl1952_field_receipts/example")
APP="motion-mirror.pyz"


def digest(blob):
    return sha256(blob).hexdigest()


def example():
    # All entries are public. Use only displacement and elapsed time.
    archive=json.loads(gzip.decompress(study.previous.OUT.read_bytes()))
    prior=[a[:9] for a in archive["acquired"]["response_table"]]
    panels=[[x.tolist() for x in tape] for tape in study.source.target()]
    for t,ack,q,u in panels:
        assert t[0]==0 and q[0]==[0.]*3 and len(u)==len(ack)==len(t)-1==len(q)-1
    return prior,panels


def build(prior,panels):
    f={"__main__.py":b"from motion.ready_mirror_cli import main\nraise SystemExit(main())\n",
       "motion/__init__.py":b"","report.html":report.DOCUMENT.encode(),
       "table.json":cli.dumps(prior).encode(),"archive.json":cli.dumps(panels).encode()}
    for m in (core.arm,core.reader,core,cli):
        path=Path(m.__file__)
        f["motion/"+path.name]=path.read_bytes()
    f["manifest.json"]=cli.dumps({k:digest(b) for k,b in f.items()}).encode()
    stream=BytesIO()
    with ZipFile(stream,"w") as z:
        for name,data in sorted(f.items()):
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def check(summary,rows):
    # Independently graded CL2003 comparison.
    for role,key in (("fixed","roll_table_fixed"),("delay","lag"),("learned","roll_table_carry")):
        earlier=summary["scores"][key]
        assert abs(earlier["all"]["mae"]-rows["summary"][role]["mae"])<1.e-10
        for trial,target in zip(rows["trials"],earlier["episodes"],strict=True):
            assert abs(trial["summary"][role]["mae"]-target)<1.e-10
    assert rows["updates"]==18 and rows["summary"]["n"]==395


def isolated(payload):
    with TemporaryDirectory() as home:
        tmp=Path(home)
        (tmp/APP).write_bytes(payload)
        def call(*args):
            return json.loads(subprocess.check_output([sys.executable,"-I","-S","-B",APP,*args,
                                                       "--json"],cwd=tmp))
        demo=call("demo","--html","demo.html")
        examples=[str((EXAMPLES/f"{j:03}.json").resolve()) for j in (1,2,3)]
        review=call("review",*examples)
        assert review["updates"]==2
        assert [t["prior_attempts"] for t in review["trials"]]==[0,1,2]
        assert not review["trials"][-1]["learned_for_next"]
        assert {p.name for p in tmp.iterdir()}=={APP,"demo.html"}
        return demo,review,(tmp/"demo.html").read_bytes()


def write(outfile,blob,record):
    if record and not outfile.exists():
        with outfile.open("xb") as f:
            f.write(blob)
    assert outfile.read_bytes()==blob,outfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args=parser.parse_args()
    p,archive=example()
    blob=build(p,archive)
    demo,review,html=isolated(blob)
    summary=json.loads(study.REPORT.read_bytes())
    check(summary,demo)
    files=[Path(__file__),study.REPORT,study.previous.OUT,ROOT/"PROTOCOL.md",
           *(EXAMPLES/f"{i:03}.json" for i in (1,2,3))]
    files.extend(Path(m.__file__).resolve().relative_to(Path.cwd()) for m in
                 (core.arm,core.reader,core,cli,report,study,study.source))
    pins={str(f):digest(f.read_bytes()) for f in files}
    pins[study.desk.desk.SOURCE]=summary["pins"][study.desk.desk.SOURCE]
    for name,item in ((APP,blob),("motion.html",html),("review.json",(cli.dumps(review)+"\n").encode())):
        write(ROOT/name,item,args.record)
        pins[str(ROOT/name)]=digest(item)
    record=dict(pins=pins,demo=demo,size=len(blob))
    write(ROOT/"summary.json",(json.dumps(record,indent=2,sort_keys=True)+"\n").encode(),args.record)
    print(demo["summary"],len(blob),digest(blob))


if __name__=="__main__":
    main()
