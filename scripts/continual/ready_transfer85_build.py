"""Build and verify the isolated CL2085 reader and its public software evidence."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import numpy as np

from . import ready_transfer85 as policy, ready_transfer85_score as score
from . import ready_transfer85_cli as cli
from .ready_flex67_build import EXAMPLES

ROOT = Path("artifacts/cl2085_ready_transfer")
BASE = Path("artifacts/cl2078_ready_images")
PROGRAM = "ready-transfer.pyz"
EDGE = Path("artifacts/cl2018_ready_edge/ready-edge.pyz")
PRIOR = Path("artifacts/cl1981_speed_curve/curve-198103.npz")
STEER = Path("artifacts/cl1992_edge_return/fit-all-199203.npz")
RATE = Path("artifacts/cl2039_response_rate/unconditional.npz")
STANCE = Path("artifacts/cl2073_ready_stance/fit.json")
PIN = policy.reader.PIN
BRANCH = ["scripts/bouncing/"+k+".py" for k in
          ("attempt","desk","practice","ready","ready_views","sandbox_stream")]
PROTOCOL = "18e565467d0ea99c0b75bcd9dd5ac7bd24785acbefd5224688ad202a4ad3acd3"
EARLIER = "b07bc24f73125954e570adfe90abcf80018ab0b7bf10897e5b4e17d8ebfc99f4"


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def earlier():
    assert digest((ROOT/"PROTOCOL.md").read_bytes()) == PROTOCOL
    assert digest((BASE/"summary.json").read_bytes()) == EARLIER
    pins = json.loads((BASE/"summary.json").read_bytes())["pins"]
    for p,h in pins.items():
        assert digest(Path(p).read_bytes()) == h, p
    assert digest(EDGE.read_bytes()) == "bc76b6ebfd25663c7b2077bd50a83224f7200b46bb33afcf065b36fd521783da"
    return {p:digest(subprocess.check_output(["git","show",PIN+":"+p])) for p in BRANCH}


def settings():
    with np.load(PRIOR) as c, np.load(STEER) as s, np.load(RATE) as r:
        model = dict(prior=c["prior"].tolist(), gains=c["gains"].tolist(), steer=s["gains"].tolist())
        with ZipFile(EDGE) as z:
            assert model == json.loads(z.read("settings.json"))
        model.update(rate=r["params"].tolist())
    fit = json.loads(STANCE.read_bytes())
    model.update(readout=fit["readout"],response=fit["response"])
    return model


def archive(tapes, model):
    """Keep only the scalar dependency modules. Replace the earlier CLI by its local loader."""
    import inspect
    files = {"__main__.py":b"from edge.ready_transfer85_cli import main\nraise SystemExit(main())\n",
             "settings.json":encode(model), "demo.json":encode(tapes)}
    with ZipFile(EDGE) as z:
        for module in cli.MODULES:
            name = "edge/"+module+".py"
            if module.startswith("ready_transfer85"):
                files[name] = Path(__file__).with_name(module+".py").read_bytes()
            elif module == "ready_edge_cli":
                imports = "from pathlib import Path\nimport re\nfrom . import field_receipts as reader\n\n"
                files[name] = (imports+inspect.getsource(cli._local)).encode()
            else:
                files[name] = z.read(name)
    assert set(files) == cli.FILES
    files["manifest.json"] = encode({k:digest(v) for k,v in files.items()})
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for k,b in sorted(files.items()):
            z.writestr(ZipInfo(k), b, compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def isolated(payload):
    with TemporaryDirectory() as directory:
        home = Path(directory)
        (home/PROGRAM).write_bytes(payload)
        def run(*args):
            return json.loads(subprocess.check_output(
                [sys.executable,"-I","-S","-B",PROGRAM,*args,"--json"],cwd=home))
        demo = run("demo")
        names = [p.name for p in EXAMPLES]
        for p in EXAMPLES:
            (home/p.name).write_bytes(p.read_bytes())
        review = run("review", *names)
        rows = review["offers"]
        assert rows[:2] == run("review", *names[:2])["offers"]
        assert [r["next_updates"] for r in rows] == [1,2,2]
        assert [r["next_posture_updates"] for r in rows] == [1,2,2]
        assert rows[1]["changed_vs_frozen"] and rows[0]["posture_next"]["carry"] != 3
        assert {p.name for p in home.iterdir()} == {PROGRAM,*names}
    return demo,review


def load(name):
    d = read(ROOT/(name+".json.gz"))
    assert d["name"] == name and all(digest(Path(p).read_bytes())==h for p,h in d["pins"].items())
    return {k:[dict(d["rows"][h["index"]], **h) for h in rows] for k,rows in d["histories"].items()}


def proof(model):
    reports = defaultdict(list)
    errors = {}
    groups = defaultdict(list)
    demo = None
    for mode,n in (("desk",8),("shift",12)):
        for i in range(n):
            name = f"{mode}-{i}"
            old = read(BASE/(name+".json.gz"))["groups"]
            histories = dict(old_carry=old["carry"],old_neutral=old["legacy"])
            if i < 2:
                histories.update(load(name))
            # Same public unshifted target before every branch. No expected
            # displacement, chosen policy, phase, contacts or grade enters replay.
            reference = old["legacy"][0]["log"][0][2]
            tapes = {}
            for role,rows in histories.items():
                results, branch, error = score.history(rows,reference,model,posture=role.endswith("carry"),
                                                       frozen=role=="reset")
                for k,v in error.items():
                    errors[k] = max(errors.get(k,0.),v)
                tapes[role] = branch
                reports[role].extend(results)
                if i < 2:
                    groups[role].extend(dict(r,room=name) for r in rows)
            if name == "desk-0":
                demo = dict(reference=reference,series=dict(neutral=tapes["neutral"],prepared=tapes["carry"]))
            print("Verified", name, flush=True)
    assert all(len(reports[k]) == 136 for k in ("old_carry","old_neutral"))
    assert all(len(rows) == 28 for rows in groups.values())
    responsive = {mode:score.responsive({k:[r for r in rows if r["room"].startswith(mode)]
                  for k,rows in groups.items()}) for mode in ("","desk","shift")}
    responsive["all"] = responsive.pop("")
    summary = dict(errors=errors, responsive=responsive,
                   replay={k:score.summarize(r) for k,r in reports.items() if k!="reset"},
                   frozen_verified_reads=sum(x["reads"] for x in reports["reset"]))
    return summary,demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true",help="Create missing results only")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    start = process_time()
    branch = earlier()
    model = settings()
    summary,tapes = proof(model)
    payload = archive(tapes,model)
    demo,review = isolated(payload)
    assert demo == json.loads(encode(cli.demo(tapes,model)))
    summary.update(archive_sha256=digest(payload), bytes=len(payload),read_only_branch=PIN,
                   source_blobs=branch)
    for name,data in ((PROGRAM,payload),("review.json",encode(review)+b"\n"),("demo.json",encode(demo)+b"\n"),
                      ("summary.json",(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())):
        p = ROOT/name
        if args.record and not p.exists():
            with p.open("xb") as f:
                f.write(data)
        assert p.read_bytes() == data,name
    print(summary["replay"],summary["errors"],len(payload),round(process_time()-start,2))


if __name__ == "__main__":
    main()
