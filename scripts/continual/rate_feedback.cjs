"use strict";
// CL1639. CL1600's learned rates inside the CL1613 bounded live readout.
// The learner sees only forecasts, response estimates, and joint history.
const renew=require("./renew_motion.cjs");
const initial=renew.run;
const {Joint}=require("./joint_moments.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const weights=require("../../artifacts/cl1600_monotone_drive/fit.json").models.free.w;
const norm=x=>clamp(x,-1.5,1.5);
function rates(h,speed,ratio,body,origin,u,v,limit){
  const centers=Array.from({length:18},(_,j)=>Math.exp(-.5*((clamp(h,-25,11)-10+2*j)/1.55)**2));
  const total=centers.reduce((a,b)=>a+b,0);
  const raw=body.map((response,i)=>{
    const x=[1,norm((speed-2.1)/.35),norm((response-.45)/.32),norm((ratio-.65)/.15),
             origin[i]/14,i-1,Math.abs(i-1),Number(ratio!==.55)];
    return centers.reduce((s,b,j)=>s+b/total*x.reduce((a,f,k)=>a+f*weights[j*8+k],0),0);
  });
  const d=raw.map((r,i)=>clamp(Math.round(r+.32*v[i]-.10*u[i]),Math.max(-8,v[i]-limit),Math.min(8,v[i]+limit)));
  return {raw,d};
}
let origin,body,revision,log;
renew.run=function(header,sample){
  log=null;
  if(header&&!header.pause){
    revision=null;
    body=header.local.response;
  }
  const out=initial(header,sample);
  if(header&&!header.pause)origin=out.origin.slice(1,4).map(x=>x/step);
  if(header?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receipt.call(this,issued);
      if(!revision&&e.count===1&&e.last&&e.ratio!=null)revision={time:e.last.time,ratio:e.ratio};
      const speed=o.rise/o.ratio;
      const time=revision?.time??(o.time+2*speed*(.55-o.ratio)/gravity);
      const h=(time-e.tick/60)*30,ratio=revision?.ratio??.55,limit=revision&&h<=0?4:7;
      const bank=this.learner,accept=bank.accept;
      const u=bank.sent.slice(1,4).map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      const change=rates(h,speed,ratio,body,origin,u,v,limit);
      log={...change,h,speed,ratio,limit,body:body.slice()};
      bank.accept=next=>{
        this.tracks.forEach((m,i)=>{
          const value=(u[i]+change.d[i])*step;
          m.inputs[0]+=value-next[i+1];
          next[i+1]=value;
        });
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return log?{...out,rateReadout:log}:out;
};
const protectedMotor=require("./camera_brake.cjs");
module.exports={rates,run:protectedMotor.run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(protectedMotor.run(role,sample))+"\n");
});
