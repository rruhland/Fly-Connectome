"use strict";
// CL1579. Single post-braking change. The arm learner observes the actual write.
require("./arm_swap.cjs");
const base=require("./settle_credit.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step}=require("./execution_memory.cjs");
const run=base.run;
let change=0;
base.run=(role,sample)=>{
  change=sample?.wristTest??0;
  const value=run(role,sample);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(x){
      if(!change)return receipt.call(this,x);
      const bank=this.learner, accept=bank.accept;
      bank.accept=next=>{
        next[3]+=change*step;
        this.tracks[2].inputs[0]+=change*step;
        accept.call(bank,next);
      };
      try{return receipt.call(this,x);}finally{bank.accept=accept;}
    };
  }
  if(change){
    if(!value.braking || Math.abs(change)!==1)throw Error("Missing active decision");
    value.braking.adjusted[2]+=change*step;
    value.wristTest=change;
  }
  return value;
};
