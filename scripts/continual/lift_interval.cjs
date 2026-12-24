"use strict";
// CL755. One direct joint update conditioned on response at several times.
const {createInterface}=require("node:readline");
const {effects}=require("./joint_moments.cjs");
const {policy}=require("./shaft_control.cjs");
const {environment}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const {body,arr,check}=require("./action_identity.cjs");
const {solve,dot}=require("./desk_response.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const rates=body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees);

function support(offsets,w,history,angle,h,pitch,speed) {
  check(h>0 && offsets.length>0 && offsets.every(x=>x>=0),"Bad deadline");
  const times=offsets.map(d=>h-d).filter(x=>x>0);
  const pending=[angle.reduce((a,b)=>a+b),...times.map(()=>0)];
  const cov=pending.map((_,i)=>pending.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*offsets.length));
  const first=arr(3,i=>{
    const feature=age=>[effects(w[i],h+age)[0],...times.map(t=>effects(w[i],t+age)[1]*rates[i])];
    history[i].forEach((du,k)=>{
      const x=feature(k+1);
      x[0]-=effects(w[i],k+1)[0];
      x.forEach((v,j)=>pending[j]+=v*du);
    });
    for(let k=0;k<h;k++) {
      const x=feature(-k);
      x.forEach((a,j)=>x.forEach((b,l)=>cov[j][l]+=a*b));
    }
    return feature(0);
  });
  const coeff=solve(cov,pending.map((v,i)=>(i?speed:pitch)-v));
  return {pending,times,change:first.map(x=>dot(x,coeff))};
}

function actor(role) {
  if(["center","drift"].includes(role)) return policy(role);
  check(["interval","mid"].includes(role),"Unknown intervention");
  return policy("center",support.bind(null,role==="mid"?[.5]:[0,1]));
}

function wrap(action,sign,swap,stress=true) {
  const e=stress?new Recurring(sign):undefined;
  const act=environment(action,sign,swap,e);
  return obs=>({...act(obs),events:stress?e.events.length:0});
}
function listen(factory) {
  let act;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) act=factory(role);
    process.stdout.write(JSON.stringify(act(sample))+"\n");
  });
}
module.exports={support,actor,wrap,listen,rates};
if(require.main===module) listen(({role,sign,swap})=>wrap(actor(role),sign,swap));
