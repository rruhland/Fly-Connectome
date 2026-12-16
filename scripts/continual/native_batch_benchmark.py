"""Compare unchanged default compilation to the within-batch build cache on CL322."""
import resource
import subprocess
import sys
import time


def measure(shared):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    module = 'scripts.continual.rate_basis_repeat'
    prefix = [sys.executable,'-m']
    slots = list(map(str,range(4)))
    if shared:
        subprocess.run(prefix+['scripts.continual.native_batch','rate_basis_repeat',*slots],check=True)
    else:
        children = [subprocess.Popen(prefix+[module,i]) for i in slots]
        assert [p.wait() for p in children]==[0]*4
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
    print('shared',shared,'wall',time.monotonic()-start,'total CPU',cpu,flush=True)


if __name__=='__main__':
    for enabled in (False,True):
        measure(enabled)
