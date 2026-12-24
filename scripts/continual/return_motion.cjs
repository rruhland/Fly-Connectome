"use strict";
// CL808. Offline continuation after a separately authorized empty-space return.
const {listen,wrap}=require("./lift_interval.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {step,limitWrite,quantize,clamp}=require("./execution_memory.cjs");
const {check,minus,add,scale}=require("./action_identity.cjs");

function update(mode,origin,prev,encoder) {
  if(mode==="hold") return prev;
  const goal=mode==="absolute"?origin.map(()=>0):origin;
  const remaining=minus(goal,prev);
  const longest=Math.max(...remaining.map(Math.abs));
  if(!longest) return prev;
  const du=remaining.map((v,j)=>{
    if(mode!=="coordinated") return clamp(v,-2*step,2*step);
    const leading=Math.sign(v)*(prev[j]-encoder[j])>=6*step;
    const rate=leading || longest<=4*step ? step : 2*step;
    return quantize(v*rate/longest);
  });
  return limitWrite(add(prev,du),prev);
}

function create({sign,swap,mode,origin}) {
  check(["hold","direct","coordinated","absolute"].includes(mode),"Unknown policy");
  let previous=origin.map(()=>0), returning=false;
  return wrap((input,q)=>{
    // Receipt history is imposed until a new public Ready request.
    const encoder=scale(minus(q,ready),degrees).map(quantize);
    if(input.ready) returning=true;
    if(returning) {
      check(!input.receipt,"Late receipt");
      previous=update(mode,origin,previous,encoder);
    } else {
      check(input.receipt && input.receipt.length===5,"Missing receipt");
      previous=input.receipt;
    }
    return {issued:previous,encoder};
  },sign,swap);
}
module.exports={create,update};
if(require.main===module) listen(create);
