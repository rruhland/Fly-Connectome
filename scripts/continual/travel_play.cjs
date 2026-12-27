"use strict";
// CL1784. Learned pitch-rate change, driven by the initial public forecast.
const actor=require("./table_observer.cjs");
const base=require("./rate_feedback.cjs");
const original=base.rates;
let law=null,first=null,n=0,change=null;
base.rates=function(h,speed,ratio,body,origin,u,v,limit){
  const out=original(h,speed,ratio,body,origin,u,v,limit);
  if(!law)return out;
  if(first===null)first=h;
  const t=first-n++;
  const b=law.w.map((_,k)=>Math.exp(-.5*((t-9+2*k)/1.35)**2));
  const y=b.reduce((x,z,k)=>x+z*law.w[k],0)/Math.max(1,b.reduce((x,z)=>x+z,0));
  change=[y,y,y];
  return {...out,raw:out.raw.map(x=>x+y)};
};
function run(role,sample){
  change=null;
  if(role&&!role.pause){law=first=null;n=0;}
  if(sample?.fromReady)law=sample.fromReady.cell;
  const out=actor.run(role,sample);
  return change?{...out,driveChange:change}:out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
