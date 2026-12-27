"use strict";
// CL1824. A signed finite difference of the acquired rate with the forecast held fixed.
require("./table_observer.cjs");
const base=require("./rate_feedback.cjs");
const rate=base.rates;
const actor=require("./landing_play.cjs"), landing=base.rates;
const {Observer}=require("./position_response.cjs");
const {clamp,step}=require("./execution_memory.cjs");
const original=Observer.prototype.observe;
let weights, q, change, error, note;
Observer.prototype.observe=function(current,...args){
  q=current;
  change=current.map((x,i)=>this.last ? x-this.last[i] : 0);
  const pred=original.call(this,current,...args);
  error=change.map((v,j)=>v-pred[j]);
  return pred;
};
base.rates=function(h,speed,ratio,body,origin,u,v,limit){
  const out=landing(h,speed,ratio,body,origin,u,v,limit);
  if(!weights) return out;
  const w=weights[ratio===.55?0:ratio<=.71?1:2];
  const nominal=t=>rate(t,speed,ratio,[.45,.45,.45],origin,u,v,limit).raw;
  const now=nominal(h),ahead=nominal(h-1),avg=(u[0]+u[1]+u[2])/3;
  note=body.map((value,j)=>{
    const x=[1,clamp((value-.45)/.32,-1.5,1.5),u[j]/24,v[j]/8,(u[j]-avg)/8,
             clamp((origin[j]+u[j]-q[j]/step)/16,-2,2),change[j]/(8*step),
             clamp(error[j]/(2*step),-2,2)];
    return clamp(ahead[j]-now[j],-4,4)*x.reduce((a,b,k)=>a+b*w[k],0);
  });
  return {...out,raw:out.raw.map((v,i)=>v+note[i])};
};
function run(role,sample){
  note=null;
  if(role&&!role.pause)weights=null;
  if(sample?.fromReady)weights=sample.fromReady.cell.timing;
  const out=actor.run(role,sample);
  return note?{...out,retime:note,driveChange:out.driveChange.map((x,j)=>x+note[j])}:out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
