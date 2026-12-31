"""Build the standard-library CL2092 numeric comparison and verify an isolated copy."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from . import ready_clock92_cli as cli,ready_transfer85_cli as old

ROOT = Path("artifacts/cl2092_ready_clock")
EXAMPLES = [Path("artifacts/cl1952_field_receipts/example")/f"{n:03}.json" for n in range(1,4)]
BASE = Path("artifacts/cl2085_ready_transfer/ready-transfer.pyz")
APP = "ready-clock.pyz"


def encode(data):
    return json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def archive():
    assert sha256(BASE.read_bytes()).hexdigest()=="06ee032139d6f683c13e6721c5107db851db1f6da7be925563ac56a9ab3c1e89"
    model = old.contents(BASE)[0]
    tapes = {}
    for src,k in (("proxy","roll"),("proxy","skip"),("mjpg","ready")):
        data = json.load(gzip.open(ROOT/f"{src}-0.json.gz"))
        tapes[src+"-"+k] = [r["record"] for r in data["groups"][k]]
    files = {"__main__.py":b"from edge.ready_clock92_cli import main\nraise SystemExit(main())\n",
             "settings.json":encode(model),"demo.json":encode(tapes)}
    with ZipFile(BASE) as z:
        for key in old.MODULES:
            if key not in ("ready_transfer85_cli","ready_transfer85_queue"):
                path = "edge/"+key+".py"
                files[path] = z.read(path)
    for key in ("ready_clock92","ready_clock92_cli"):
        files["edge/"+key+".py"] = Path(__file__).with_name(key+".py").read_bytes()
    files["manifest.json"] = encode({k:sha256(v).hexdigest() for k,v in files.items()})
    stream = BytesIO()
    with ZipFile(stream,"w") as z:
        for name,payload in sorted(files.items()):
            assert len(payload)<=4*1024**2
            z.writestr(ZipInfo(name),payload,compress_type=ZIP_DEFLATED)
    return model,tapes,stream.getvalue()


def isolated(program):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/APP).write_bytes(program)
        names = [p.name for p in EXAMPLES]
        for p in EXAMPLES:
            (path/p.name).write_bytes(p.read_bytes())

        def run(*args):
            cmd = [sys.executable,"-I","-S","-B",APP,*args,"--json"]
            return json.loads(subprocess.check_output(cmd,cwd=path))

        demo,review = run("demo"),run("review",*names)
        offers = review["histories"]["local"]["offers"]
        assert offers[:2]==run("review",*names[:2])["histories"]["local"]["offers"]
        assert [o["updates"] for o in offers]==[1,2,2]==[o["preceding_updates"] for o in offers]
        assert all(o["proposed"]==o["preceding_proposals"] for o in offers)
        assert {p.name for p in path.iterdir()}=={APP,*names}
        return demo,review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Require assertions")
    model,tapes,program = archive()
    demo,review = isolated(program)
    expected = {k:cli.history(records,model) for k,records in tapes.items()}
    assert demo["histories"]==json.loads(encode(expected))
    for k,rows in demo["histories"].items():
        offers = rows["offers"]
        assert all(not o["changed_vs_observed"] and o["logged"]==o["overlap"]==o["proposed"] for o in offers)
        print(k,offers[-1]["updates"],offers[-1]["preceding_updates"])
    for name,b in ((APP,program),("review.json",encode(review)+b"\n"),("demo.json",encode(demo)+b"\n")):
        path = ROOT/name
        if args.record and not path.exists():
            with path.open("xb") as f:
                f.write(b)
        assert path.read_bytes()==b,name
    print(len(program),sha256(program).hexdigest())


if __name__=="__main__":
    main()
