"use strict";
// CL1648. Apply the existing learned direct motor at two optical horizons.
const renew=require("./renew_motion.cjs");
const next=require("./next_flight.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const g=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const original=renew.run;
let variant,body,fit,log;

function first(h,v,request){
  if(h<0)return request;
  return request.map((x,i)=>clamp(x,v[i]-2,v[i]+2));
}

renew.run=function(header,sample){
  log=null;
  if(header&&!header.pause){
    variant=header.effort;
    if(!["ease","approach"].includes(variant))throw Error("Missing early effort");
    body=header.local.response;
  }
  const out=original(header,sample);
  if(header?.commands?.length){
    fit=header.choice;
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receipt.call(this,issued);
      const h=(o.time-2*o.rise/g-e.tick/60)*30;
      if(h<0)return receipt.call(this,issued);
      const bank=this.learner,accept=bank.accept;
      const u=bank.sent.slice(1,4).map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      bank.accept=target=>{
        const plain=target.slice(1,4).map((x,i)=>x/step-u[i]);
        const request=variant==="ease"?plain:next.choice(fit,h,.55,o.rise/o.ratio,body,[0,0,0],u,v).d;
        const rates=first(h,v,request);
        log={h,plain,request,rates};
        this.tracks.forEach((m,i)=>{
          const x=(u[i]+rates[i])*step;
          m.inputs[0]+=x-target[i+1];
          target[i+1]=x;
        });
        accept.call(bank,target);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return log?{...out,effort:log}:out;
};
const motor=require("./camera_brake.cjs");
module.exports={first,run:motor.run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(motor.run(role,sample))+"\n");
});
