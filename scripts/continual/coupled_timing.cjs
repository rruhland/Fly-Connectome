"use strict";
// CL1736. A second horizon on the same measurements. Do not change the clock.
require("./plant_switch.cjs").install(JSON.parse(process.env.CL1709_PLANT));
const actor=require("./shared_opening.cjs");
const base=require("./rate_feedback.cjs");
const model=require("../../artifacts/cl1735_local_timing/fit.json");
const [early,late]=model.centers;
let cue=null, amount=0;
function weight(h,revised,strong,signal){
  const offset=revised?early.length+Number(strong)*late.length:0;
  const basis=(revised?late:early).map(v=>Math.exp(-.5*((h-v)/1.6)**2));
  const w=model.weights[Number(signal>0)];
  return Math.tanh(Math.abs(signal)*basis.reduce((s,v,i)=>s+v*w[i+offset],0)
       /Math.max(1,basis.reduce((s,v)=>s+v,0)));
}
function mix(a,b){return a+Math.abs(amount)*(b-a);}
function neighbor(h){return h+model.shift*Math.sign(amount);}
const evaluate=actor.Policy.prototype.read;
actor.Policy.prototype.read=function(h,speed,ratio,body,origin,obs,low,revised){
  if(!Number.isFinite(cue))throw Error("No preparation evidence");
  amount=weight(h,revised,ratio>.71,cue);
  const args=[speed,ratio,body,origin,obs,low,revised];
  const x=evaluate.call(this,h,...args);
  // The acquired shared policy chooses the same leaf for all starts.
  // Use an empty repeat batch to avoid observing a mark twice.
  args[4]={samples:[]};
  const y=evaluate.call(this,neighbor(h),...args);
  return mix(x,y);
};
const original=base.rates;
base.rates=function(h,...args){
  const a=original(h,...args),b=original(neighbor(h),...args);
  return {...a,raw:a.raw.map((x,i)=>mix(x,b.raw[i]))};
};
function run(header,sample){
  if(header&&!header.pause)cue=null;
  if(sample && Object.hasOwn(sample,"clockInput")){
    cue=sample.clockInput;
    delete sample.clockInput;
  }
  const out=actor.run(header,sample);
  return out.recourse?{...out,clockEvidence:[cue,amount]}:out;
}
module.exports={weight,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
