"use strict";
// CL1570. CL1530 plus the acquired rise response when the camera supports it.
const w=require("../../artifacts/cl1568_return_motion/fit.json").w;
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
let cue,revision;
function correction(h,obs,response,origin){
  const y=clamp(obs.location/2,-1.5,1.5),z=clamp((obs.gap-1.4)/.7,-1.5,1.5);
  return response.map((b,j)=>{
    const q=clamp((b-.55)/.35,-1.5,1.5);
    const x=[1,y,Math.abs(y),y*z,z,q*y,q,origin[j]/step/14,j-1];
    let d=0;
    for(let k=0;k<4;k++){
      const a=Math.exp(-.5*((4-3*k-h)/1.55)**2);
      d+=a*x.reduce((s,v,i)=>s+v*w[9*k+i],0);
    }
    return clamp(d,-3,3);
  });
}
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
    cue=revision=null;
    mode=role.stopMode;
    if(!["instant","reset","fixed","base","guard"].includes(mode))throw Error("Missing response mode");
    if(!profile||mode==="reset")profile=new Observer(prior,false);
    profile.reset();
    body=role.local.response;
  }
  if(sample?.rise)cue=sample.rise;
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
      const e=this.effect,o=e.open;
      if(revision===null&&e.count===1&&e.last&&e.ratio!=null)revision=e.last.time;
      const at=revision??(o.time+2*(o.rise/o.ratio)*(.55-o.ratio)/gravity);
      const h=30*(at-e.tick/60),limit=revision!==null&&h<=0?4:7;
      const v=this.tracks.map(m=>m.inputs[0]/step);
      const bias=cue?.use?correction(h,cue,body,origin):[0,0,0];
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const adjusted=raw.map((x,i)=>{
          const d=(x-old[i])/step;
          const rate=cue?.use?clamp(Math.round(d+bias[i]),Math.max(-8,v[i]-limit),Math.min(8,v[i]+limit)):d;
          return old[i]+step*bounded(rate,old[i]/step,origin[i]/step);
        });
        log={raw,adjusted,bias,h,limit,used:!!cue?.use};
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
