"use strict";
// CL1206. Ask for one discrete transfer on the feasible movement.
const player=require("./mixed_install.cjs");
const {Joint}=require("./joint_moments.cjs");
const receive=Joint.prototype.receipt;
const {balance,moments}=require("./moment_share.cjs");
const {step,limitWrite}=require("./execution_memory.cjs");
const {dot,add,minus}=require("./action_identity.cjs");

function cost(w,history,change){
  let energy=0;
  for(let j=0;j<3;j++){
    let last=dot(w[j],history[j]);
    for(let k=0;k<w[j].length;k++){
      const v=w[j][k]*change[j]+history[j].reduce((s,x,i)=>s+x*(w[j][k+i+1]??0),0);
      energy+=(v-last)**2;
      last=v;
    }
  }
  return energy;
}

function exchange(w,history,h,raw,old,zero){
  const prev=add(old,zero);
  const feasible=x=>minus(limitWrite(add(limitWrite(add(old,x),old),zero),prev),prev);
  const original=feasible(raw);
  const shift=minus(balance(w,history,h,original).change,original);
  const lo=shift.indexOf(Math.min(...shift)),hi=shift.indexOf(Math.max(...shift));
  if(shift[lo]>=0 || shift[hi]<=0)return original;
  const d=shift.map((_,j)=>j===lo?-step:j===hi?step:0);
  const change=add(original,d);
  if(feasible(change).some((v,i)=>v!==change[i]))return original;
  const {pitch,rate}=moments(w,h);
  const deviation=(dot(pitch,d)/.35)**2+(dot(rate,d)/.016)**2;
  return cost(w,history,change)<cost(w,history,original)*(1-deviation)?change:original;
}

let origin;
Joint.prototype.receipt=function(issued){
  const drive=this.readout;
  this.readout=(w,history,angle,h,...rest)=>{
    const out=drive(w,history,angle,h,...rest);
    const change=exchange(w,history,h,out.change,this.learner.sent.slice(1,4),origin);
    return {...out,change,balance:{original:out.change}};
  };
  try{return receive.call(this,issued);}
  finally{this.readout=drive;}
};
function run(role,sample){
  const out=player.run(role,sample);
  if(role && !role.pause)origin=out.origin.slice(1,4);
  return out;
}
module.exports={exchange,cost};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
