"use strict";
// CL1519. One response-conditioned motor increment on each allowed exchange.
const original=require("./renew_motion.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const w=require("../../artifacts/cl1518_early_drive/fit.json").w;
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
let body,mode,cue,log,table;

function bias(h,body){
  let mean=0,response=0;
  for(let i=0;i<8;i++){
    const b=Math.exp(-.5*((h-8+2*i)/1.65)**2);
    mean+=w[i]*b;
    response+=w[i+8]*b;
  }
  return body.map(z=>clamp(mean+clamp((z-.45)/.32,-1.5,1.5)*response,-5,5));
}
function run(role,sample){
  log=null;
  if(role&&!role.pause){
    mode=role.preloadMode;
    if(!["learned","base","constant","frozen"].includes(mode))throw Error("Missing practice mode");
    cue=null;
    table??=role.local.response.slice();
    body=mode==="constant"?table:role.local.response;
  }
  const out=original.run(role,sample);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o||mode==="base")return receipt.call(this,issued);
      if(cue===null&&e.count===1&&e.last&&e.ratio!=null)cue=e.last.time;
      const at=cue??(o.time+2*(o.rise/o.ratio)*(.55-o.ratio)/gravity);
      const h=30*(at-e.tick/60),lim=cue!==null&&h<=0?4:7;
      const b=bias(h,body);
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),v=this.tracks.map(m=>m.inputs[0]/step);
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const goal=raw.map((x,i)=>{
          const rate=Math.round((x-old[i])/step+b[i]);
          return old[i]+step*clamp(rate,Math.max(-8,v[i]-lim),Math.min(8,v[i]+lim));
        });
        const target=limitWrite(goal,old);
        log={h,b,body,raw,target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-next[i+1];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return log?{...out,preload:log}:out;
}
module.exports={bias,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
