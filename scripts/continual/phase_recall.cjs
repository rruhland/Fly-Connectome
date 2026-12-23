"use strict";
// CL734. Optical memory changes only time. New labels arrive after an
// observed flight transition, and are exported only at restart.
const {createInterface}=require("node:readline");
const {Preview}=require("./rebound_preview.cjs");
const {Credit}=require("./motion_credit.cjs");
const {forecast,episode}=require("./exposure_motor.cjs");
const {estimate,ratio}=require("./impact_clock.cjs");
const {check,arr}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");

function empty() {
  return arr(3,()=>({sum:0,n:0}));
}
function correction(memory,role,stage) {
  if(role==="lead") return 0;
  if(role==="fixed") return .010;
  const rows=role==="global"?memory:[memory[role==="cross"?2-stage:stage]];
  return clamp(rows.reduce((s,r)=>s+r.sum,0)/(.25+rows.reduce((s,r)=>s+r.n,0)),-.04,.04);
}

class Trace extends Preview {
  constructor() {
    super("lead");
    this.angles=[];
    this.fits=[];
  }
  observe(now,q,fit) {
    this.angles.push(ratio(q));
    const effort=super.observe(now,q,fit);
    this.imageFit=fit?{now,raw:fit.raw,stage:fit.stage,time:fit.time}:null;
    if(this.count===1 && fit) this.fits.push(this.imageFit);
    if(this.count===2 && this.label) this.available=this.angles.length;
    return effort;
  }
  report() {
    return {...super.report(),imageFit:this.imageFit};
  }
  update(memory,tilt) {
    if(this.available==null || !this.fits.length || tilt==null) return {memory,label:null};
    const last=this.fits.at(-1);
    const result=estimate(this.angles.slice(0,this.available),last.raw,tilt);
    if(!result) return {memory,label:null};
    const label=last.raw-result.shift;
    const out=memory.map(({sum,n},stage)=>{
      const values=this.fits.filter(v=>v.stage===stage);
      if(!values.length) return {sum,n};
      // Give every offer at most one observation per phase.
      const mean=values.reduce((s,f)=>s+f.raw-label,0)/values.length;
      return {sum:sum+clamp(mean,-.04,.04),n:n+1};
    });
    return {memory:out,label};
  }
}

function create({role,swap,memory}) {
  check(["lead","fixed","phase","cross","global"].includes(role),"Unknown phase condition");
  const effect=new Trace(),recovery=new Credit(effect,"lead");
  const fit=window=>{
    const sample=forecast(window);
    if(!sample) return null;
    const stage=Math.min(window.length-3,2);
    return {...sample,raw:sample.time,time:sample.time-correction(memory,role,stage),stage};
  };
  const step=episode("clock",effect,fit,recovery,swap);
  return {step,save:tilt=>effect.update(memory,tilt)};
}
module.exports={empty,correction,create};
if(require.main===module) {
  let trial;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role && role!=="save") {
      check(!trial,"One activation per restart");
      trial=create(role);
    }
    const out=role==="save"?trial.save(sample):trial.step(sample);
    process.stdout.write(JSON.stringify(out)+"\n");
  });
}
