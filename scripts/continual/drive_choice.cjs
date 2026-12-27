"use strict";
// CL1765. One choice per preparation. No change to safety, limits or timing.
const motor=require("./table_observer.cjs");
const {Policy}=require("./shared_opening.cjs");
const {Observer}=require("./position_response.cjs");
const base=require("./rate_feedback.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const read=Policy.prototype.read,observe=Observer.prototype.observe,rates=base.rates;
let cell=null,extra=null,measured=null,correction=null;
Policy.prototype.read=function(...args){
  extra=read.apply(this,args);
  return extra;
};
Observer.prototype.observe=function(q,...args){
  measured=q.slice();
  return observe.call(this,q,...args);
};
base.rates=function(h,speed,ratio,body,origin,u,v,limit){
  const out=rates(h,speed,ratio,body,origin,u,v,limit);
  if(!cell)return out;
  if(extra===null||!measured)throw Error("Missing current observation");
  const ref=rates(h,speed,ratio,[.45,.45,.45],origin,u,v,limit);
  correction=ref.raw.map((a,i)=>{
    const d=Math.tanh((a+extra)/6),lag=clamp((origin[i]+u[i]-measured[i]/step)/16,-2,2);
    return cell[0][i]*Math.max(d,0)+cell[1][i]*Math.min(d,0)
          +cell[2][i]*v[i]/8+cell[3][i]*lag;
  });
  return {...out,raw:out.raw.map((a,i)=>a+correction[i])};
};
function run(header,sample){
  correction=extra=measured=null;
  if(header&&!header.pause)cell=null;
  if(sample?.fromReady)cell=sample.fromReady.cell;
  const out=motor.run(header,sample);
  return correction?{...out,driveChange:correction}:out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
