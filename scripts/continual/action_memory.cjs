"use strict";
// CL741. Transfer a time correlation, without storing or replaying a stroke.
const {createInterface}=require("node:readline");
const {readFileSync}=require("node:fs");
const {gunzipSync}=require("node:zlib");
const {body,arr,minus,dot,goal,check}=require("./action_identity.cjs");
const {actor,effects}=require("./joint_moments.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {environment}=require("./recorded_motion.cjs");
const {step,clamp}=require("./execution_memory.cjs");

function table() {
  let xx=0,xy=0,pairs=0;
  for(let i=0;i<4;i++) {
    const file="artifacts/cl636_action_sense/case-"+i+".json.gz";
    for(const r of JSON.parse(gunzipSync(readFileSync(file))).rows) {
      r.steps.forEach((n,j)=>{
        let ref=r.ref;
        const increments=[];
        for(let k=0;k<n;k++) {
          const next=goal(ref,r.u[j][k]);
          const d=minus(next,ref);
          if(k>=2) {
            const u=increments[k-2];
            xx+=dot(u,u);
            xy+=dot(u,d);
            pairs++;
          }
          increments.push(d);
          ref=next;
        }
      });
    }
  }
  check(xx>0 && Math.abs(xy)<xx,"Invalid autocorrelation");
  return {rho:xy/xx,pairs};
}
const memory=table();
const rates=body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees);

function condition(rho,w,history,angle,h,pitch,speed) {
  const previous=history.map(u=>u[0]);
  const carry=previous.map(x=>rho*x);
  if(h<=1) return {change:carry.map(x=>x*.5),remaining:0};
  let p=angle.reduce((x,y)=>x+y),v=0;
  let aa=.35**2,av=0,vv=.016**2;
  let range=0;
  const gain=arr(3,i=>{
    history[i].forEach((du,k)=>{
      const [a,b]=effects(w[i],h+k+1);
      p+=du*(a-effects(w[i],k+1)[0]);
      v+=du*b*rates[i];
    });
    // Integrate the covariance of changes directly into two outputs.
    // With d_t = rho*d_(t-1) + noise, a unit innovation contributes
    // a discounted sum of the learned effects to each terminal feature.
    let a=0,b=0;
    for(let j=Math.ceil(h)-1;j>=0;j--) {
      const [f,g]=effects(w[i],h-j);
      range+=8*step*Math.abs(g*rates[i]);
      a=rho*a+f;
      b=rho*b+g*rates[i];
      aa+=a*a;av+=a*b;vv+=b*b;
    }
    return [a,b];
  });
  const capped=clamp(speed,v-range,v+range);
  const dp=pitch-p-dot(gain.map(x=>x[0]),carry);
  const dv=capped-v-dot(gain.map(x=>x[1]),carry);
  const det=aa*vv-av*av;
  check(det>0,"Singular covariance");
  const xy=[(vv*dp-av*dv)/det,(aa*dv-av*dp)/det];
  return {change:gain.map((x,j)=>carry[j]+dot(x,xy)),remaining:range,capped,pending:[p,v]};
}

function create(role,sign,swap) {
  check(["online","zero","frozen"].includes(role),"Unknown intervention");
  const rho=role==="zero"?0:memory.rho;
  const motor=actor(role==="frozen"?"frozen":"online",condition.bind(null,rho));
  return environment(motor,sign,swap);
}
module.exports={create,condition,memory};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.role,msg.role.sign,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
