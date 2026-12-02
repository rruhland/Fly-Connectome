"""Read archived ordinary joint/reference transitions without any native rollout."""
from pathlib import Path
import json,gzip,xml.etree.ElementTree as ET,numpy as np
B=Path('artifacts'); D=B/'tt302_original_stereo_replay'; E=B/'tt331_direct_preparation'
load=lambda p:json.load(gzip.open(p,'rt') if p.suffix=='.gz' else p.open())
P=load(D/'protocol.json'); qsets={}
ald={'tt287-live':B/'tt287_ordinary_cell_learning/live.json.gz','tt291-live':B/'tt291_full_memory_course/live.json.gz'}
axes=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
m=ET.parse('scripts/experimental/tt19_so101_assets/so101_new_calib_camera.xml')
limits=np.asarray([list(map(float,m.find(f'.//joint[@name="{a}"]').attrib['range'].split())) for a in axes])
trace=load(B/'tt332_rejoin_diagnostic/attained-prefixes.json.gz')
stride=np.asarray(trace['ref_step_max_rad'])/.8
oldbody=np.asarray(load(B/'tt321_relative_feedback/effect-support.json')['body']['coefficients'])
dt=1/60.; span=2*dt;groups={}; ext={}; blind={}; complete={}
for k,path in ald.items():
 o=load(path);qsets[k]=o
def dataset(Q,R,X,ids):
 # keep strictly contiguous observed encoder triples, even if camera has no packet
 ix=np.arange(2,len(Q)-2)
 ix=ix[(ids[ix]-ids[ix-2]==2)&(ids[ix+2]-ids[ix]==2)]
 prev=np.asarray(Q[ix]-Q[ix-2])/span; got=np.asarray(Q[ix+2]-Q[ix])/span
 qa=Q[ix]; r0=R[ix]; r1=R[ix+2]; rm=R[ix-2]
 lag0=r0-qa; lag1=r1-qa; slew=(r1-r0)/span; old_slew=(r0-rm)/span
 f0=np.stack((prev,lag1,np.ones_like(prev)),axis=-1)
 normq=(qa-np.asarray([0.,-1.65,-1.4,1.05,-.6]))/.80
 u=prev/3.; c=slew/3.; e=lag0/.12
 rev=(prev*slew<0).astype(float)*abs(c); d=(old_slew-slew)/3.
 # State dependent two-tick correction with reduced, previous/current signed slew only
 full=np.stack([np.ones_like(u),u,e,c,d,normq,normq*u,normq*e,normq*c,u*abs(u),c*abs(c),e*abs(e),
                rev,rev*np.sign(c),e*rev,u*rev],axis=-1)
 masks={}
 speed=(np.max(abs(got),axis=1)>.25)|(np.max(abs(slew),axis=1)>.25)
 masks['moving']=speed
 masks['reversing']=np.any((prev*slew<0)&(abs(prev)>.30)&(abs(slew)>.30),axis=1)&speed
 if X is not None:
  x=X[ix]
  masks['visible_low_middle']=((x[:,4]<-.9)&(abs(x[:,0])<.25)&(x[:,2]<1.00)&(x[:,1]<-1.15)&(x[:,1]>-1.50)&speed)
 return dict(y=got,persist=prev,base=f0,features=full,mask=masks)
for item in P['roster']:
 k=item['source']
 if k not in ald:continue
 j=item['i']; i=item['id']; rep=load(D/f'{k}-{j:02}-{i}.json.gz')
 stock=qsets[k]; r=stock['rows'][j]
 raw=np.asarray(rep['encoder_blade']); full_q=raw[:,1:7]
 u=np.asarray(r['actions'])[:,:5]; Q=full_q[:,:5]
 R=np.empty_like(Q); R[0]=stock['ready'][:5]
 for t in range(len(R)-1):R[t+1]=np.clip(R[t]+stride*u[t],*limits.T)
 X=np.asarray([v[1] if v[1] is not None else np.full(6,np.nan) for v in rep['public_estimate']])
 assert len(Q)==len(R)==len(X) and rep['same_events_placements_score']
 groups[i]=dataset(Q,R,X,np.arange(len(Q)))
 complete[i]=(full_q,R,np.asarray(r['actions']),stock['ready'])
for role,acc in zip(('entry','blind'),(ext,blind)):
 for r in load(E/(role+'.json.gz'))['rows']:
  z=r['tt331']['trace']
  if len(z)<5:continue
  Q=np.asarray([v['encoders'] for v in z]);R=np.asarray([v['reference'][:5] for v in z])
  X=np.asarray([v['state'] if v['state'] is not None else np.full(6,np.nan) for v in z])
  acc[r['shot']['id']]=dataset(Q,R,X,np.asarray([v['tick'] for v in z]))
def fit(data,key):
 rows=[(a[key],a['y']) for a in data if len(a['y'])]
 x=np.concatenate([a/np.sqrt(len(a)) for a,b in rows],axis=0)
 y=np.concatenate([b/np.sqrt(len(b)) for a,b in rows],axis=0)
 x=np.swapaxes(x,0,1); y=y.T
 return np.asarray([np.linalg.solve(a.T@a+np.eye(a.shape[1])*(.12 if key=='features' else .005),a.T@b)
                    for a,b in zip(x,y)])
def screen(tag,test):
 each={}
 for i,v in test.items():
  tr=[g for j,g in groups.items() if i!=j]
  if not len(v['y']):continue
  pred={
   'persistence':v['persist'],
   'TT295':np.einsum('txp,px->tx',v['base'],oldbody),
   'refit_linear':np.einsum('txp,xp->tx',v['base'],fit(tr,'base')),
   'pose_slew_reversal':np.einsum('txp,xp->tx',v['features'],fit(tr,'features'))}
  for k,m in v['mask'].items():
   if np.any(m):
    err=np.asarray([(a-v['y'])[m] for a in pred.values()])
    vals=np.mean(err**2,axis=(1,2))
    levels=np.quantile(np.max(abs(err),axis=2)*span*1000,.9,axis=1)
    each.setdefault(k,[]).append((i,m.sum(),vals,levels))
 for k,a in each.items():
  e=np.sqrt(np.mean([v[2] for v in a],axis=0)); p90=np.mean([v[3] for v in a],axis=0)
  print(tag,k, 'groups',len(a),'rows',sum(v[1] for v in a),'rms',np.round(e,4),'p90_worstjoint_mrad_mean',np.round(p90,1))


if __name__=="__main__":
    print("Methods: persistence, fixed TT295, same-form refit, pose/slew/reversal")
    for scope, values in (("leave-one-release-out",groups),("unseen-TT331-entry",ext),("unseen-TT331-blind",blind)):
        screen(scope,values)
