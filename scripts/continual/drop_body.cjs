"use strict";
// CL1332. Observe measured joint changes and the commands that preceded them.
// Only previous activations inform the next drop's pitch readout.
const {change}=require("./energy_play.cjs");
const player=require("./compact_transfer.cjs");
const {Joint}=require("./joint_moments.cjs");
const {Observer}=require("./position_response.cjs");
const {step,limitWrite}=require("./execution_memory.cjs");
const g=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const broad=require("../../artifacts/cl952_body_recheck/priors.json").broad;
let w,update,profile,origin,body,log;
function run(role,sample){
  log=null;
  if(role?.commands?.length){
    w=role.energy;
    update=role.association==="online";
    if(w.length!==15||!w.every(Number.isFinite)||!["online","frozen"].includes(role.association))
      throw Error("Invalid shared readout");
    profile=new Observer(broad,false);
  }
  const out=player.run(role,sample);
  if(role&&!role.pause){
    origin=out.origin.slice(1,4).map(x=>x/step);
    profile.reset();
    body=[0,1,2].map(j=>profile.read(j).slice(0,3).reduce((s,x)=>s+x,0));
  }
  if(role?.commands?.length){
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receive.call(this,issued);
      const h=(o.time-e.tick/60)*30+60*o.rise/o.ratio*(.57-o.ratio)/g;
      if(h<-.5)return receive.call(this,issued);
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      bank.accept=next=>{
        const d=change(w,h,o.ratio,o.rise/o.ratio,body,origin,u,v);
        const target=limitWrite(old.map((x,i)=>x+step*d[i]),old);
        log={h,body,raw:next.slice(1,4),target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-next[i+1];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  if(sample&&out.started){
    profile.observe(out.encoder,update);
    profile.accept(out.issued.slice(1,4).map((x,i)=>x-step*origin[i]));
  }
  return sample?{...out,energy:log}:out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
