from pathlib import Path
import subprocess
import pytest
from scripts.continual.native_batch import compile_once,launch


def test_local_build_key_ignores_output_and_keeps_flags(tmp_path):
    calls = []

    def fake(args,**kw):
        calls.append(args)
        Path(args[-1]).write_bytes(str(len(calls)).encode())
        return subprocess.CompletedProcess(args,0,b'',b'')

    compile_run = compile_once(fake,tmp_path)
    base = ['c++','-shared','-fPIC','scripts/experimental/tt29_rally_rollout.cpp']
    for i,flag in enumerate(('-O3','-O3','-O2')):
        path = tmp_path/f'out{i}.so'
        args = base+[flag,'-o',str(path)]
        assert compile_run(args,check=True,capture_output=True).args==args
        assert path.read_bytes()==(b'2' if i==2 else b'1')
    assert len(calls)==2


def test_distinct_slots_required():
    with pytest.raises(ValueError):
        launch('rate_basis_repeat',['1','1'])
