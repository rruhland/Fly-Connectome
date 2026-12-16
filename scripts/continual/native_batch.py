"""Launch native study slots, sharing identical C++ builds inside a single run.

Example: python -m scripts.continual.native_batch rate_basis_trials 0 1 2 3
Use for runs in one immutable checkout with identical environment and toolchain.
The temporary cache does not survive the batch. No global compiler changes.
"""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch


def compile_once(run,folder):
    def run_cached(args=None,*extra,**kwargs):
        # Only the specific synchronous one-source build form in tt*.py.
        if (extra or not isinstance(args,list) or args[:1]!=['c++']
                or '-shared' not in args or '-fPIC' not in args or args[-2]!='-o'
                or set(kwargs)-{'check','capture_output'} or not kwargs.get('check')
                or not str(args[-1]).endswith('.so')):
            return run(*extra,**kwargs) if args is None else run(args,*extra,**kwargs)
        sources = [Path(x) for x in args if str(x).endswith('.cpp')]
        if len(sources)!=1 or sources[0].resolve().parent!=Path('scripts/experimental').resolve():
            return run(args,**kwargs)
        key = sha256(json.dumps(list(map(str,args[:-1]))).encode()+sources[0].read_bytes()).hexdigest()
        output = Path(args[-1])
        shared = folder/(key+'.so')
        with (folder/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if shared.exists():
                shutil.copyfile(shared,output)
                with (folder/(key+'.hits')).open('a') as log:
                    log.write('1\n')
                empty = b'' if kwargs.get('capture_output') else None
                return subprocess.CompletedProcess(args,0,empty,empty)
            result = run(args,**kwargs)
            tmp = shared.with_suffix('.partial')
            shutil.copyfile(output,tmp)
            tmp.replace(shared)
            return result
    return run_cached


def worker(module,slot,folder):
    sys.argv = [module,slot]
    with patch.object(subprocess,'run',compile_once(subprocess.run,Path(folder))):
        runpy.run_module('scripts.continual.'+module,run_name='__main__')


def launch(module,slots):
    if not module.isidentifier() or len(set(slots))!=len(slots):
        raise ValueError('Use a continual module name and distinct slots')
    with TemporaryDirectory(prefix='paired-builds-') as temp:
        start = monotonic()
        workers = []
        try:
            for slot in slots:
                workers.append(subprocess.Popen([sys.executable,'-m','scripts.continual.native_batch',
                                                 module,slot,'--worker',temp]))
            codes = [p.wait() for p in workers]
        finally:
            for proc in workers:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        files = Path(temp)
        report = dict(seconds=monotonic()-start,compiled=len(list(files.glob('*.so'))),
                      reused=sum(len(p.read_text().splitlines()) for p in files.glob('*.hits')),codes=codes)
        print(json.dumps(report),flush=True)
        if any(codes):
            raise RuntimeError('Worker failed')
        return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module')
    parser.add_argument('slots',nargs='+')
    parser.add_argument('--worker')
    args = parser.parse_args()
    if args.worker:
        worker(args.module,args.slots[0],args.worker)
    else:
        launch(args.module,args.slots)
