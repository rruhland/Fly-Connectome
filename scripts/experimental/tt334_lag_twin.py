"""Compare the actual stock motor twin with fitted forward response."""
from pathlib import Path
from .tt334_lag_archive import *
from time import process_time
from scripts.experimental.tt37_optical_clinic import OpticalClinic
from scripts.experimental.tt29_rally_physics import BladeIK, NOMINAL_NO_LOAD, mujoco
from scripts.experimental.tt31_ready import centered
result={}
for i,(q,r,u,ready) in complete.items():
 rows=groups[i]; features=rows['features']
 if not len(features):continue
 fit_body=fit([v for j,v in groups.items() if j!=i],'features')
 moving=np.flatnonzero(rows['mask']['moving']); low=np.flatnonzero(rows['mask']['visible_low_middle'])
 rows_check=sorted(set(low.tolist()+np.linspace(0,len(moving)-1,min(45,len(moving)),dtype=int).tolist()) if not len(moving) else set(low.tolist()+moving[np.linspace(0,len(moving)-1,min(45,len(moving)),dtype=int)].tolist()))
 if not rows_check:continue
 wanted={j+2:j for j in rows_check}
 with centered(ready):
  c=OpticalClinic(body=True)
 a=c.twin; m=c.body_model; b=c.body_state
 n=c.predict.micro; ik=BladeIK(a)
 clone=mujoco.MjData(m)
 # Read the nominal fixture's gripper rate and command bound; the five tested axes use archived TT332 rates.
 R=np.c_[r,np.zeros(len(r))]
 rGrip=c.actuators[5]
 inc=a._joint_increments[rGrip]*(a.control_dt/a.model.opt.timestep)
 R[0,5]=ready[5]
 for k in range(1,len(r)):
  R[k,5]=np.clip(R[k-1,5]+inc*u[k-1,5],a._joint_low[rGrip],a._joint_high[rGrip])
 def predict(d,ref):
  inc=(ref-d.ctrl[c.actuators])/n
  for _ in range(n):
   d.ctrl[c.actuators]=np.clip(d.ctrl[c.actuators]+inc,a._joint_low[c.actuators],a._joint_high[c.actuators])
   v=d.qvel[c.dofs]/NOMINAL_NO_LOAD
   m.actuator_forcerange[c.actuators,0]=c.limits[:,0]*np.clip(1.+v,0,1)
   m.actuator_forcerange[c.actuators,1]=c.limits[:,1]*np.clip(1.-v,0,1)
   mujoco.mj_step(m,d)
 out=[]
 try:
  for t in range(max(wanted)+1):
   with centered(ready):
    c.propagate(t,q[t],R[t])
   if t not in wanted:continue
   j=wanted[t]
   mujoco.mj_copyData(clone,m,b)
   ft=m.actuator_forcerange.copy()
   start=clone.qpos[c.positions][:5].copy()
   for tick in (t+1,t+2):
    predict(clone,R[tick])
   m.actuator_forcerange[:]=ft
   pred=clone.qpos[c.positions][:5].copy()
   shifted=q[t,:5]+pred-start
   regression=q[t,:5]+span*np.einsum('xp,xp->x',features[j],fit_body)
   fixed=q[t,:5]+span*np.einsum('xp,px->x',rows['base'][j],oldbody)
   persistent=2*q[t,:5]-q[t-2,:5]
   origin,face=ik.pose(q[t+2,:5])
   data=[]
   for y in (persistent,fixed,regression,pred,shifted):
    xyz,normal=ik.pose(y)
    data.append([np.linalg.norm(xyz-origin)*1e3,np.degrees(np.arccos(np.clip(normal@face,-1,1))),np.max(abs(y-q[t+2,:5]))*1e3])
   out.append((int(t),[k for k,g in rows['mask'].items() if g[j]],data))
 finally:a.close()
 result[i]=out
print('orders: persistence, TT295, pose/slew/reversal, real seeded MuJoCo twin, same twin with observed q at t as endpoint offset')
for key in ('moving','reversing','visible_low_middle'):
 rms=[];p90=[];ct=[]
 for out in result.values():
  selected=np.asarray([x[2] for x in out if key in x[1]])
  if len(selected):
   ct.append(len(selected)); rms.append(np.mean(selected**2,axis=0));p90.append(np.quantile(selected,.90,axis=0))
 print(key,len(ct),sum(ct),'release balanced rms xyz(mm)/angle(deg)/max-axis-mrad:',np.sqrt(np.mean(rms,axis=0)).round(2).tolist(),'p90',np.mean(p90,axis=0).round(2).tolist())
Path('artifacts/tt334_archived_lag/twin-endpoints.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
