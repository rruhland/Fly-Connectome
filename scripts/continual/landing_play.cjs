"use strict";
// CL1774. Direct joint-rate change from the observed state and earlier practice.
const actor=require("./table_observer.cjs");
const {Policy}=require("./shared_opening.cjs");
const base=require("./rate_feedback.cjs");
const {clamp}=require("./execution_memory.cjs");
const read=Policy.prototype.read, original=base.rates;
let law=null,last=null,side=null,change=null;
Policy.prototype.read=function(h,speed,ratio,body,origin,obs,...args){
  if(law && side===null)for (const m of obs.samples){
    if(!m)continue;
    if(last&&m.t>last.t&&m.vz>0){
      const pos=m.y+.250*(m.y-last.y)/(m.t-last.t);
      side=clamp(pos/.065,-1.5,1.5);
      break;
    }
    last=m;
  }
  return read.call(this,h,speed,ratio,body,origin,obs,...args);
};
base.rates=function(h,speed,ratio,body,origin,u,v,limit){
  const out=original(h,speed,ratio,body,origin,u,v,limit);
  if(!law)return out;
  const b=[8,4,1,-2].map(t=>Math.exp(-.5*((h-t)/1.85)**2));
  const denom=Math.max(1,b.reduce((x,y)=>x+y,0));
  const pos=origin.reduce((x,y)=>x+y,0)/42;
  change=body.map((r,i)=>{
    const y=Array.from({length:5},(_,j)=>b.reduce((a,z,k)=>a+z/denom*law.w[k][i][j],0));
    return clamp(y[0]+y[1]*pos+y[2]*(law.erase?0:side??0),-14,14)
          +y[3]*clamp((r-.45)/.32,-1.5,1.5)+y[4]*v[i]/8;
  });
  return {...out,raw:out.raw.map((r,i)=>r+change[i])};
};
function run(role,sample){
  change=null;
  if(role&&!role.pause)law=last=side=null;
  if(sample?.fromReady)law=sample.fromReady.cell;
  const out=actor.run(role,sample);
  return change?{...out,driveChange:change,projectedY:side}:out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
