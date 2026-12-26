"use strict";
const {Track,adjust}=require("./edge_play.cjs");
const player=require("./compact_transfer.cjs");
const {Joint,effects}=require("./joint_moments.cjs");
const {step,quantize,clamp}=require("./execution_memory.cjs");
const {dot,check}=require("./action_identity.cjs");
const {point}=require("./movement_field.cjs");
const {fraction}=require("./response_blend.cjs");
const {weights}=require("../../artifacts/cl1261_pose_forecast/fit.json");
const sum=v=>v.reduce((s,x)=>s+x,0);

class Memory {
  constructor(mode){
    check(["adapt","locked","cold"].includes(mode),"Unknown model");
    this.w=weights.map(x=>mode==="cold"?0:x);
    this.P=weights.map((_,i)=>weights.map((_,j)=>i===j?1/8:0));
    this.updating=mode!=="locked";
    this.seen=0;
  }
  reset(origin){
    this.pending=[];
    this.i=-1;
    this.last=null;
    this.origin=origin;
  }
  observe(q){
    this.i++;
    const due=this.pending.filter(p=>p.at<=this.i);
    this.pending=this.pending.filter(p=>p.at>this.i);
    for(const {at,x,base} of due){
      const actual=q+(this.last-q)*(this.i-at);
      if(this.updating){
        const err=actual-base-dot(x,this.w);
        const g=this.P.map(v=>dot(v,x)),den=1+dot(g,x);
        for(let i=0;i<g.length;i++){
          this.w[i]+=g[i]*err/den;
          for(let j=0;j<g.length;j++)this.P[i][j]-=g[i]*g[j]/den;
        }
      }
      this.seen++;
    }
    this.rise=this.last===null?null:q-this.last;
    this.last=q;
  }
  forecast(n,old,u,alpha,count){
    if(!n || n.h<2 || n.h>6 || this.rise===null)return null;
    const delta=u.map((v,i)=>clamp(v+this.origin[i],-34*step,34*step)-this.origin[i]-old[i]);
    const after=dot(n.weights.map(w=>effects(w,n.h)[0]),delta);
    const base=n.pending[0]+after;
    const z=(n.h-4)/2,lag=sum(old)-this.last,d=sum(delta),v=this.rise;
    const x=[1,z,z*z,this.last/3,lag/2,d/2,v/2,sum(this.origin)/4,n.aim/3,
             n.demand/.2,base/3,alpha,Number(count>=2),after/2,z*v,z*d,z*lag,z*alpha];
    this.pending.push({at:this.i+n.h,x,base});
    return {before:u,x,base,shift:dot(x,this.w),seen:this.seen};
  }
}

let eye,memory;
function run(role,sample){
  if(role){
    if(role.commands?.length)memory=new Memory(role.edge);
    const out=player.run(role,sample);
    if(!role.pause){
      eye=new Track();
      memory.reset(out.origin.slice(1,4));
    }
    return out;
  }
  const y=eye.observe(sample),receive=Joint.prototype.receipt;
  let side=null,follow=null,observed=false;
  Joint.prototype.receipt=function(issued){
    const bank=this.learner,accept=bank.accept,old=bank.sent.slice(1,4);
    const e=this.effect;
    const alpha=point(e,old,this.angle,this.tracks.map(m=>m.inputs[0]),null)?fraction(e.ratio,"fresh"):0;
    check(!observed,"Duplicate motor read");
    memory.observe(sum(this.angle.map(quantize)));
    observed=true;
    bank.accept=next=>{
      const n=this.note,u=next.slice(1,4);
      follow=memory.forecast(n,old,u,alpha,e.count);
      if(follow){
        const pending=[n.pending[0]+follow.shift,...n.pending.slice(1)];
        side=adjust({...n,pending},old,u,y,false);
        if(side)this.tracks.forEach((m,i)=>{
          m.inputs[0]+=side.after[i]-next[1+i];
          next[1+i]=side.after[i];
        });
      }
      accept.call(bank,next);
    };
    try{return receive.call(this,issued);}finally{bank.accept=accept;}
  };
  try{
    const out=player.run(role,sample);
    if(!observed)memory.observe(sum(out.encoder)-sum(memory.origin));
    return {...out,side,follow};
  }finally{Joint.prototype.receipt=receive;}
}
module.exports={run,Memory};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
