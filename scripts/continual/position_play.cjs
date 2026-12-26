"use strict";
// CL1587. Direct joint targets conditioned on the current observed rebound.
const {run:early,bounded}=require("./stopping_play.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,quantize}=require("./execution_memory.cjs");
const {Observer}=require("./position_response.cjs");
const prior=require("../../artifacts/cl952_body_recheck/priors.json").broad;
const weights=require("../../artifacts/cl1583_position_motor/fit.json").learned;
const response=m=>[0,1,2].map(i=>m.read(i).slice(0,3).reduce((a,b)=>a+b,0));
const clip=x=>clamp(x,-1.5,1.5);
function context(ratio,speed,body,origin,start){
  return body.map((b,i)=>[1,clip((ratio-.70)/.15),clip((speed-2.1)/.35),
    clip((b-.45)/.32),origin[i]/14,start[i]/24,i-1]);
}
function position(h,x){
  const basis=Array.from({length:16},(_,j)=>Math.exp(-.5*((clamp(h,-26,8)-6+2*j)/1.55)**2));
  const total=basis.reduce((a,b)=>a+b,0);
  return x.map(row=>basis.reduce((y,t,j)=>
    y+t*row.reduce((s,r,k)=>s+r*weights[7*j+k],0),0)/total);
}
let mode,origin,body,local,lock,info,seen;
function run(role,sample){
  info=null;seen=false;
  if(role&&!role.pause){
    mode=role.condition;
    if(!["carry","fixed","reset"].includes(mode))throw Error("Missing position mode");
    lock=null;
    local=new Observer(prior,false);
    body=role.local.response;
  }
  const result=early(role,sample);
  if(role&&!role.pause)origin=result.origin.slice(1,4).map(x=>x/step);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receipt.call(this,issued);
      const observed=this.angle.map((q,i)=>quantize(q+origin[i]*step));
      local.observe(observed,mode==="reset");
      seen=true;
      const bank=this.learner, accept=bank.accept;
      const u=bank.sent.slice(1,4).map(x=>x/step);
      const v=this.tracks.map(m=>m.inputs[0]/step);
      bank.accept=next=>{
        if(!lock&&e.count===1&&e.last&&e.ratio!=null){
          const b=mode==="carry"?body.slice():response(local);
          lock={at:e.last.time,x:context(e.ratio,o.rise/o.ratio,b,origin,u),body:b};
        }
        if(lock){
          const h=30*(lock.at-e.tick/60), limit=h<=0?4:7;
          const goal=position(h,lock.x);
          const adjusted=goal.map((y,i)=>{
            const rate=clamp(Math.round(.65*(y-u[i])+.35*v[i]),Math.max(-8,v[i]-limit),Math.min(8,v[i]+limit));
            return step*(u[i]+bounded(rate,u[i],origin[i]));
          });
          info={h,goal,body:lock.body,adjusted};
          this.tracks.forEach((m,i)=>{m.inputs[0]+=adjusted[i]-next[i+1];next[i+1]=adjusted[i];});
        }
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  if(sample&&result.started){
    if(!seen)local.observe(result.encoder,mode==="reset");
    local.accept(result.issued.slice(1,4).map((x,i)=>x-origin[i]*step));
  }
  if(info){
    result.braking.adjusted=info.adjusted;
    result.position=info;
  }
  return result;
}
module.exports={position,context,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
