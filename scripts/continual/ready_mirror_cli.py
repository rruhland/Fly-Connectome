"""Replay public sample motions or local copies. This offline program has no arm interface."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from . import ready_mirror as core


def dumps(data):
    return json.dumps(data,separators=(",",":"),allow_nan=False,sort_keys=True)


def demo(data):
    for ts,ack,q,u in data:
        samples=tuple((t-ts[0],s-ts[0],delta,t1-ts[0],position)
                      for t,s,delta,t1,position in zip(ts[:-1],ack,u,ts[1:],q[1:],strict=True))
        yield core.Tape(samples,True,"archive study")


def text(report):
    print(report["title"]+"  /  "+report["source"])
    print("Mean absolute error in nominal counts. Lower is closer to the encoders.")
    print("Drop     Reads   Fixed    Lag  Learned    Memory for next drop")
    def line(n,row,status):
        values="   —      —      —   "
        if row["n"]:
            values=" ".join(f"{row[k]['mae']:6.2f}" for k in ("fixed","delay","learned"))
        print(f"{n:>4} {row['n']:9d}  {values}    {status}")
    for i,d in enumerate(report["trials"],1):
        status="updated" if d["learned_for_next"] else "held ("+d["status"]+")"
        line(i,d["summary"],status)
    line("All",report["summary"],str(report["updates"])+" updates")
    print(report["notice"])


def html(report,template):
    # Only internally generated statuses, fixed labels and relative numbers.
    content=dumps(report).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    if template.count("__SO101_DATA__")!=1:
        raise ValueError("Invalid template")
    return template.replace("__SO101_DATA__",content)


def bundle(path):
    with ZipFile(path) as z:
        index=json.loads(z.read("manifest.json"))
        if len(z.infolist())!=len(index)+1 or set(z.namelist())!=set(index)|{"manifest.json"}:
            raise ValueError("The local package is incomplete")
        for name,checksum in index.items():
            if sha256(z.read(name)).hexdigest()!=checksum:
                raise ValueError("The local package has changed")
        return (json.loads(z.read("table.json")),json.loads(z.read("archive.json")),
                z.read("report.html").decode("utf-8"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("demo","review"))
    parser.add_argument("records",nargs="*",type=Path,help="Chronological copies of one Ready v3 session")
    parser.add_argument("--json",action="store_true",help="Summary only, excluding per-reading traces")
    parser.add_argument("--html",type=Path,help="Write a new private .html file containing relative movements")
    args=parser.parse_args()
    if (args.mode=="demo")==bool(args.records):
        parser.error("Use demo alone, or review followed by local JSON file names in order.")
    try:
        prior,data,template=bundle(sys.argv[0])
        if args.mode=="demo":
            report=core.compare(prior,demo(data),"Desk 65 development archive")
        else:
            report=core.compare(prior,core.local(args.records),"Local Ready session")
        if args.html:
            if args.html.suffix.lower()!=".html":
                raise ValueError("Use a new .html file")
            doc=html(report,template)
            try:
                with args.html.open("x",encoding="utf-8",newline="\n") as f:
                    f.write(doc)
            except OSError:
                raise ValueError("Report not written. Choose a new private filename.") from None
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        for trial in report["trials"]:
            del trial["rows"]
        print(dumps(report))
    else:
        text(report)
        if args.html:
            print("Keep the saved report private. It contains relative movement traces.")
    return 0
