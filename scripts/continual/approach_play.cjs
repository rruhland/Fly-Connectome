"use strict";
const {Track}=require("./edge_play.cjs");
const player=require("./compact_transfer.cjs");
const {Joint}=require("./joint_moments.cjs");
const {limitWrite,step}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");

function adjust(note,old,u,y,reverse){
  if(!note || y===null || Math.abs(y)<=.02 || note.h<5 || note.h>8)return null;
  const drive=Math.sign(y)*(reverse?1:-1)*Math.min(2,(Math.abs(y)-.02)/.005);
  const after=limitWrite(u.map(x=>x+step*drive),old);
  return {y,target:drive,predicted:y,before:u,after};
}

let eye,mode;
function run(role,sample){
  if(role){
    if(role.commands?.length){
      mode=role.edge;
      check(["approach","startup","reverse"].includes(mode),"Unknown lateral method");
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
