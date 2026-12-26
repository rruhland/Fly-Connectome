"use strict";
const player=require("./compact_transfer.cjs");
const {Joint,effects}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const {lever}=require("./face_response.cjs");
const {dot,check}=require("./action_identity.cjs");
const mean=a=>a.reduce((v,w)=>v+w,0)/a.length;

class Track {
  constructor(){this.rows=[];this.stamp=-Infinity;}
  observe(obs){
    this.age??=obs.delay;
    check(this.age>=.015 && this.age<=.085,"Missing frame age");
    for(const m of obs.samples){
      if(!m)continue;
      const t=m.t-.5;
      check(t>this.stamp && t<=obs.now+1e-9 && Number.isFinite(m.y),"Invalid side mark");
      if(t-this.stamp>.085)this.rows=[];
      this.stamp=t;
      this.rows.push([t,m.y]);
      if(this.rows.length>4)this.rows.shift();
    }
    if(!obs.allowed)return null;
    if(obs.shaft)return obs.shaft.raw_y+.1*obs.shaft.raw_vy;
    if(obs.now-this.stamp>.085 || this.rows.length<3 || this.stamp-this.rows[0][0]>.160+1e-9)return null;
    const t=mean(this.rows.map(r=>r[0])),y=this.rows.map(r=>r[1]),dt=this.rows.map(r=>r[0]-t);
    return mean(y)+dot(dt,y)/dot(dt,dt)*(obs.now+.1+this.age-t);
  }
}

function adjust(note,old,u,y,reverse){
  if(!note || y===null || Math.abs(y)<=.03 || note.h<2 || note.h>6)return null;
  const response=note.weights.map(w=>effects(w,note.h));
  const p=response.map(r=>r[0]),v=response.map((r,i)=>r[1]*lever[i]*.03);
  const predicted=note.pending[0]+dot(p,u.map((x,i)=>x-old[i]));
  const target=-Math.sign(y)*Math.min(2,(Math.abs(y)-.03)/.015);
  const error=Math.sign(target)*Math.max(0,Math.sign(target)*(target-predicted));
  const direction=p.map((a,i)=>a-v[i]*dot(p,v)/(.008**2+dot(v,v)));
  const gain=error/(.35**2+dot(p,direction));
  const peak=Math.max(2*step,...direction.map(d=>Math.abs(d*gain)));
  const delta=direction.map(d=>(reverse?-1:1)*d*gain*2*step/peak);
  const after=limitWrite(u.map((x,i)=>x+delta[i]),old);
  return {y,target,predicted,before:u,after};
}

let eye,mode;
function run(role,sample){
  if(role){
    if(role.commands?.length){
      mode=role.edge;
      check(["track","startup","reverse"].includes(mode),"Unknown lateral method");
    }
    if(!role.pause)eye=new Track();
    return player.run(role,sample);
  }
  const y=eye.observe(sample);
  const receive=Joint.prototype.receipt;
  let side=null;
  Joint.prototype.receipt=function(issued){
    const bank=this.learner,accept=bank.accept,old=bank.sent.slice(1,4);
    bank.accept=next=>{
      side=adjust(this.note,old,next.slice(1,4),y,mode==="reverse");
      if(side)this.tracks.forEach((m,i)=>{
        m.inputs[0]+=side.after[i]-next[1+i];
        next[1+i]=side.after[i];
      });
      accept.call(bank,next);
    };
    try{return receive.call(this,issued);}finally{bank.accept=accept;}
  };
  try{return {...player.run(role,sample),side};}
  finally{Joint.prototype.receipt=receive;}
}
module.exports={run,Track,adjust};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
