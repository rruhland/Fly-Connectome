"use strict";
// CL1530. Use the encoder now, leave room to brake on the next read.
const original=require("./renew_motion.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,quantize}=require("./execution_memory.cjs");
const {Observer}=require("./position_response.cjs");
const prior=require("../../artifacts/cl952_body_recheck/priors.json").broad;
const capacity=d=>Math.min(8,d,Math.floor((d+4)/2));
function bounded(x,u,o){
  return clamp(x,-capacity(Math.min(34+u,34+u+o)),capacity(Math.min(34-u,34-u-o)));
}

let profile,mode,body,origin,seen,log;
function run(role,sample){
  seen=log=null;
  if(role&&!role.pause){
    mode=role.stopMode;
    if(!["instant","reset","fixed","base","guard"].includes(mode))throw Error("Missing response mode");
    if(!profile||mode==="reset")profile=new Observer(prior,false);
    profile.reset();
    body=role.local.response;
  }
  const out=original.run(role,sample);
  if(role&&!role.pause)origin=out.origin.slice(1,4);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      if(!this.effect.open||mode==="base")return receipt.call(this,issued);
      if(seen)throw Error("Repeated movement");
      seen=this.angle.map((q,i)=>quantize(q+origin[i]));
      profile.observe(seen,mode!=="fixed");
      if(mode!=="guard"){
        body.forEach((_,i)=>{body[i]=profile.read(i).slice(0,3).reduce((a,b)=>a+b,0);});
      }
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4);
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const adjusted=raw.map((x,i)=>old[i]+step*bounded((x-old[i])/step,old[i]/step,origin[i]/step));
        log={raw,adjusted};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=adjusted[i]-raw[i];next[i+1]=adjusted[i];});
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  if(sample&&out.started&&mode!=="base"){
    if(seen&&!seen.every((x,i)=>x===out.encoder[i]))throw Error("Encoder differs");
    if(!seen)profile.observe(out.encoder,mode!=="fixed");
    profile.accept(out.issued.slice(1,4).map((x,i)=>x-origin[i]));
    if(out.choice&&!log)throw Error("Missing action");
  }
  return log?{...out,braking:log}:out;
}
module.exports={bounded,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
