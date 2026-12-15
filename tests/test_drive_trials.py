import numpy as np
from scripts.continual import drive_trials as job,drive_trials_score as score,low_sweep,pan_drive

LIMITS = np.array([[.08666667]*5,[-1.92,-1.745,-1.69,-1.66,-2.74],[1.92,1.745,1.69,1.66,2.84]])


def test_drives_obey_reference_bounds():
    for motor in (pan_drive,low_sweep):
        for role in motor.ROLES:
            f = [-.27,1.24,.25,1.,-3.,0.]
            ref = LIMITS[1]
            u,q,t = job.motion(motor,f,LIMITS,role,ref)
            assert abs(u).max()<=.8 and t>0
            path = ref+np.cumsum(u*LIMITS[0],axis=0)
            assert (path>=LIMITS[1]-1e-10).all() and (path<=LIMITS[2]+1e-10).all()


def test_archive_commands_and_gates():
    for motor in (pan_drive,low_sweep):
        x = score.report(motor)
        assert x['live']==(motor==pan_drive)
        assert not x['capability']
