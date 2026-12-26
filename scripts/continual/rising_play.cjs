"use strict";
// CL1211. Transient cue from a rising pair, with no change to release logic.
const player=require("./mixed_install.cjs");
const {Joint}=require("./joint_moments.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const g=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function evidence(p,q,now,age){
  const dt=q.t-p.t;
  if(!(dt>0 && dt<=.085 && q.z>p.z))return;
  const v=(q.z-p.z)/dt-g*dt/2;
  const square=v*v+2*g*(q.z-.026);
  if(square<=0)return;
  const rise=Math.sqrt(square),time=q.t-age+(v+rise)/g;
  if(time>now)return {time,rise,at:now};
}
let best,pairs,last,age,useRate;
const receive=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued){
  const e=this.effect,now=e.tick/60;
  if(!e.open || e.count || !e.last || e.last.time>now)return receive.call(this,issued);
  for(const [a,b] of pairs){
    const fresh=evidence(a,b,now,age);
    if(fresh && (!best || best.rise<fresh.rise))best=fresh;
  }
  const base=e.open;
  if(!best || !(base.time>now && best.time>now && best.time-now<14/30))return receive.call(this,issued);
  const ratio=clamp(best.rise/Math.max(.25,-e.last.incoming),.4,1.05);
  const effort=clamp((Math.sqrt(2*g*.16)-ratio*best.rise)/(1+ratio),-.45,.45);
  e.open={...base,time:best.time,effort:useRate?effort:base.effort};
  try{
    const result=receive.call(this,issued);
    check(this.note,"Missing current request");
    this.note.rising={...best,ratio,effort,useRate};
    return result;
  }finally{e.open=base;}
};
function run(role,sample){
  if(role && !role.pause){
    check(typeof role.useRate==="boolean","Unknown launch condition");
    useRate=role.useRate;
    best=last=age=null;
  }
  pairs=[];
  if(sample){
    age??=sample.delay;
    check(age>=.02 && age<=.08,"Missing clock");
    for(const p of sample.samples){
      if(!p)continue;
      if(last)pairs.push([last,p]);
      last=p;
    }
  }
  return player.run(role,sample);
}
module.exports={evidence,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
