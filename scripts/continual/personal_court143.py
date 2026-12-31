"""Assemble an import-free browser version of the short offline CL2130 court."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
import json
import os
import re
import subprocess
import sys

import numpy as np
from . import power_practice130 as fast,power_practice130_panel as actor
from . import motion_school122_fit as measured,body_mirror as curve

ROOT=Path("artifacts/cl2143_personal_court")
PLAN=ROOT/"PROTOCOL.md"
HERE=Path(__file__).parent
PORT=HERE/"personal_court143.hpp"
DRIVER=HERE/"personal_court143.cpp"
MODULE=ROOT/"practice.wasm"
BUNDLE=ROOT/"example.json"
BUILD=ROOT/"build.json"
NAMES=("joint_clock87.hpp","wrist_clock79.hpp","blade_clock84.hpp","fast_impact.cpp",
       "sliding_impact.inc")
SEED=2143000
VERSION="0.14.1"
RANGE=(0,160)
ROLES=("carry","reset","frozen")
TICKS=96


def cpp():
    s=fast.body(fast.OLD)
    # Keep one field at a time. The host passes only the rolling learned
    # state to a new offer. Remove unused batch and native pointer APIs.
    s=s[:s.index('extern "C" int face96_trials')]
    s=s[:s.index('extern "C" int size87')]+PORT.read_text()+"\n"+s[s.index("namespace practice65 {"):]
    for filename in NAMES:
        s=fast.replace(s,'#include "'+filename+'"',(HERE/filename).read_text().strip())
    s=s.replace("#pragma once","")
    s=s.replace("#include <vector>","")
    # WebAssembly without exception support. A failed simulator invariant
    # stops execution, rather than returning any unchecked partial data.
    s,count=re.subn(r'throw std::\w+\("[^"]+"\)',r'__builtin_trap()',s)
    assert count==7 and "throw " not in s
    s=fast.replace(s,"++ordinal; z=sample[14];","""
            if(ordinal>=steps-1)__builtin_trap();
            app143.events[5*ordinal]=sample[0];
            ++ordinal; z=sample[14];""")
    s=fast.replace(s,"bool fresh=eye.expose(j,noise+j*7,history);","""
        state.court.observe(app143.truth+j*26);
        bool fresh=eye.expose(j,noise+j*7,history);""")
    s=fast.replace(s,"if(eye.expired && end==steps)end=j;","""
        if(eye.expired && end==steps){
            end=j;
            hold143(state,ref);
        }""")
    s=fast.replace(s,"score.report(out,start,end);","""
    if(end==steps)hold143(state,ref);
    for(int i=0;i<score.ordinal;i++){
        auto a=app143.events+i*5;
        a[1]=score.speed[i+1]; a[2]=score.clearance[i+1];
        a[3]=score.radius[i+1]; a[4]=score.center[i+1];
    }
    score.report(out,start,end);""")
    return s+DRIVER.read_text()


def build():
    z=os.environ.get("ZIG","zig")
    if subprocess.check_output([z,"version"]).decode().strip()!=VERSION:
        raise RuntimeError("Expected Zig "+VERSION)
    with TemporaryDirectory() as directory:
        script=Path(directory)/"practice.cpp"
        script.write_text(cpp())
        args=[z,"c++","-target","wasm32-wasi","-mexec-model=reactor","-std=c++17","-O3","-ffp-contract=off",
              "-fno-exceptions","-fno-rtti","-fno-math-errno",
              "-Wl,--no-entry","-Wl,--export=area143","-Wl,--export=simulate143",
              "-Wl,--strip-all",str(script),"-o",str(MODULE)]
        subprocess.run(args,check=True)


def cases():
    # Reuse the eight plausible materials and poses for the same eight drops.
    # Age/offset errors, missed exposures and blur are drawn once and shared
    # across all response hypotheses, modes and paired heights.
    d=fast.draw(SEED,8,8,True)
    p=np.stack([[actor.app.source.source(i,h)[0] for i in range(8)] for h in RANGE])
    assert p.shape==(2,8,8,192) and d.lens.shape==(8,8,TICKS,7)
    return p,d.lens


def data(files):
    models,_,_=actor.materials(files)
    p,e=cases()
    paths=measured.records()
    assert len(paths)==18
    return dict(prior=measured.table().tolist(),paths=list(map(asdict,paths)),
              base=fast.base.prior().tolist(),drive=models[0].tolist(),
              physical=p.tolist(),lens=e.tolist())


def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,allow_nan=False,separators=(",",":"),default=lambda a:a.item())
        f.write("\n")


def dependencies():
    return {PLAN,PORT,DRIVER,Path(__file__),measured.PRIOR,Path(measured.__file__),
            Path(measured.body.__file__),Path(curve.__file__),Path(measured.data.__file__),
            Path(measured.data.desk.__file__),Path(measured.data.desk.desk.__file__),
            Path(actor.__file__),Path(actor.app.source.__file__),*(HERE/name for name in NAMES)}


def pack():
    t=process_time()
    files=dependencies()
    result=data(files)
    print(len(result["base"]),len(result["drive"]),len(result["paths"]),flush=True)
    assert (len(result["base"]),len(result["drive"]))==(106,48)
    write(BUNDLE,result)
    origin=measured.data.desk.desk.SOURCE
    raw=subprocess.check_output(["git","show",origin])
    write(BUILD,dict(cpu=process_time()-t,pins=fast.delivery.pins(files|{BUNDLE,MODULE}),
             source=sha256(cpp().encode()).hexdigest(),git={origin:sha256(raw).hexdigest()},
             zig=VERSION))


if __name__=="__main__":
    for key in sys.argv[1:]:
        {"build":build,"pack":pack}[key]()
