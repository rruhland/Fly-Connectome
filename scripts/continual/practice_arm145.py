"""Package an offline file. No network, serving, hardware or activation."""
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json
import sys
from time import process_time
from unittest.mock import patch

from . import personal_court143_score as check
from .personal_court143_score import lab,precise,fast

ROOT=Path("artifacts/cl2145_practice_arm")
PLAN=ROOT/"PROTOCOL.md"
APP=ROOT/"practice-arm.html"
BINARY=ROOT/"movie.wasm"
BUILD=ROOT/"build.json"
SOURCE=Path(__file__)
SCENE=SOURCE.with_suffix(".cpp")
IMPORT=SOURCE.with_name("ready_path144.js")
HTML=SOURCE.with_suffix(".html")
CSS=SOURCE.with_suffix(".css")
APP_JS=SOURCE.with_suffix(".js")
VERIFY=SOURCE.with_suffix(".cjs")
SCORE=ROOT/"summary.json"


def pinned(p):
    d=json.loads(p.read_bytes())
    assert d["pins"]==fast.delivery.pins(map(Path,d["pins"]))
    return d


def generate():
    return precise.align(lab.cpp())+"\n"+SCENE.read_text()


def compile_viewer():
    d=pinned(precise.REPORT)
    pinned(check.OUT)
    assert d["source"]==sha256(precise.align(lab.cpp()).encode()).hexdigest()
    assert not BINARY.exists() and not BUILD.exists()
    src=generate()
    with patch.multiple(lab,cpp=lambda:src,MODULE=BINARY):
        lab.build()
    lab.write(BUILD,dict(zig=lab.VERSION,source=sha256(src.encode()).hexdigest(),
                 pins=fast.delivery.pins({SCENE,BINARY,check.OUT,PLAN,precise.REPORT})))


def engine():
    s=check.JS.read_text()
    s=fast.replace(s,'simulate143,_initialize','simulate143,movie145,_initialize')
    return fast.replace(s,'this.play=simulate143;','''this.play=simulate143;
      this.capture=end=>{
        check(Number.isInteger(end) && end>=1 && end<=96);
        return new Float64Array(memory.buffer,movie145(),(end+15)*22*26).slice();
      };''')


def render():
    assert pinned(BUILD)["source"]==sha256(generate().encode()).hexdigest()
    pinned(check.OUT)
    s=HTML.read_text()
    assets={"STYLE":CSS.read_text(),"ENGINE":engine(),"LOADER":IMPORT.read_text(),
           "JS":APP_JS.read_text(),"BINARY":b64encode(BINARY.read_bytes()).decode(),
           "DATA":lab.BUNDLE.read_text().strip()}
    for key,v in assets.items():
        assert "</script" not in v.lower()
        s=fast.replace(s,"__"+key+"__",v)
    return s


def pack():
    with APP.open("x",encoding="utf-8",newline="") as f:
        f.write(render())


def audit():
    import subprocess
    from tempfile import TemporaryDirectory
    assert APP.read_text()==render()
    start=process_time()
    with TemporaryDirectory() as td:
        subprocess.run(["node",str(VERIFY),str(APP),td],check=True)
        checks=json.loads((Path(td)/"checked.json").read_bytes())
    files={PLAN,SOURCE,SCENE,BUILD,APP,BINARY,IMPORT,HTML,CSS,APP_JS,VERIFY,check.JS,
           check.OUT,lab.BUNDLE,precise.REPORT,*map(Path,checks["fixtures"])}
    lab.write(SCORE,dict(checks=checks,cpu=process_time()-start+checks["cpu"],
              pins=fast.delivery.pins(files)))


if __name__=="__main__":
    for word in sys.argv[1:]:
        {"build":compile_viewer,"pack":pack,"audit":audit}[word]()
