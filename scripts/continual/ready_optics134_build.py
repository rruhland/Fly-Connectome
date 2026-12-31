"""Build a deterministic Python 3.10+ timing reviewer and verify it in isolation."""
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .ready_optics134_audit import EXAMPLES, ROOT, pins, save

APP = "ready-optics.pyz"
DIRECT = ("field_receipts", "field_vision", "reversal111", "ready_optics134", "ready_optics134_cli",
          "ready_optics134_clip", "field_proof129", "isolation119", "isolation119_contrast")


def source(name):
    return Path(__file__).with_name(name+".py")


def subset(module, header, names):
    path = source(module)
    raw = path.read_text().splitlines(True)
    items = []
    for node in ast.parse("".join(raw)).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            begin = min([node.lineno]+[d.lineno for d in node.decorator_list])
            items.append("".join(raw[begin-1:node.end_lineno]))
    assert len(items)==len(names)
    return (header+"\n\n"+"\n\n".join(items)).encode()


def archive():
    files = {"edge/"+name+".py": source(name).read_bytes() for name in DIRECT}
    files["edge/field_session.py"] = subset("field_session", "from dataclasses import dataclass",
                                           {"Cue", "Screen"})
    files["edge/release_optics.py"] = subset("release_optics",
        "from math import sqrt\nfrom . import field_vision as fv", {"_paired"})
    files["edge/clear_release97_review.py"] = subset("clear_release97_review",
        "import json, re\nfrom pathlib import Path\nfrom base64 import b64encode\nfrom . import field_receipts as reader",
        {"require", "local", "relative", "cameras", "summarize"})
    # Keep only the image checks. No learner, command generation or checkpoint.
    raw = source("field_proof129_dual").read_text()
    prefix = raw[:raw.index("def early(")].split("def retreat(")[0]
    prefix = prefix.replace("from . import ready_clock92 as earlier", "")
    files["edge/field_proof129_dual.py"] = subset("field_proof129_dual", prefix, {"retreat", "early", "late"})
    files.update({"edge/__init__.py": b"", "example.json": (ROOT/"demo.json").read_bytes(),
                  "example.zip": (ROOT/"demo.zip").read_bytes(),
                  "__main__.py": b"from edge.ready_optics134_cli import main\nmain()\n"})
    files["manifest.json"] = json.dumps({k:sha256(v).hexdigest() for k,v in files.items()}, sort_keys=True).encode()
    body = BytesIO()
    with ZipFile(body, "w") as z:
        for key, buf in sorted(files.items()):
            z.writestr(ZipInfo(key), buf, compress_type=ZIP_DEFLATED)
    return body.getvalue()


def isolated(program):
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d/APP).write_bytes(program)
        for p in [*EXAMPLES, ROOT/"demo.json", ROOT/"demo.zip"]:
            (d/p.name).write_bytes(p.read_bytes())
        originals = {p.name:sha256(p.read_bytes()).digest() for p in d.iterdir()}

        def run(*args, images=False):
            cmd = [sys.executable, "-I", "-S", "-B"]
            if images:
                # Isolate cwd and expose only the two existing test libraries.
                import cv2
                import numpy as np
                paths = [str(Path(x.__file__).resolve().parent.parent) for x in (cv2, np)]
                cmd.extend(["-c", "import sys,runpy;sys.path.extend("+repr(paths)+");"
                            "sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')"])
            cmd.extend([APP, *args, "--json"])
            if images:
                cmd.append("--images")
            return json.loads(subprocess.check_output(cmd, cwd=d))

        demo = run("demo")
        assert demo == run("review", "demo.json", "--clip", "demo.zip")
        assert demo["events"][0]["kind"] == "reversal" and demo["events"][0]["time_ms"] == 0.
        expected = json.loads((ROOT/"demo-images.json").read_bytes())
        assert expected == run("demo", images=True) == run("review", "demo.json", "--clip", "demo.zip", images=True)
        assert expected["events"][0]["image"]["result"] == "seen"
        examples = [run("review", p.name) for p in EXAMPLES]
        assert all(any(e["kind"] == "reversal" and e["status"] == "after changed write"
                       for e in a["events"]) for a in examples)
        assert originals == {p.name:sha256(p.read_bytes()).digest() for p in d.iterdir()}
        return demo


def main():
    if not __debug__:
        raise ValueError("Assertions required")
    start = process_time()
    recording = sys.argv[1:] == ["--record"]
    files = [source(name) for name in (*DIRECT, "field_session", "release_optics", "clear_release97_review",
                              "field_proof129_dual", "ready_optics134_build", "ready_optics134_audit")]
    program = archive()
    demo = isolated(program)
    save(APP, program, recording)
    save("demo-marks.json", (json.dumps(demo, sort_keys=True, separators=(",", ":"))+"\n").encode(), recording)
    save("build.sha256", pins(files+EXAMPLES+[ROOT/n for n in ("demo.json", "demo.zip", "demo-images.json")]), recording)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    print("CPU", round(process_time()-start+children.ru_utime+children.ru_stime, 3))
    print(APP, len(program), sha256(program).hexdigest())


if __name__ == "__main__":
    main()
