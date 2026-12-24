"use strict";
// CL813. Same mechanics as CL808. Isolate a one-axis version of its taper.
const {update,create}=require("./return_motion.cjs");
const {listen,wrap}=require("./lift_interval.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {quantize}=require("./execution_memory.cjs");
const {minus,scale,check}=require("./action_identity.cjs");

listen(header=>{
  const {mode,sign,swap,origin}=header;
  if(mode!=="taper") return create(header);
  let previous,returning=false;
  return wrap((input,q)=>{
    const encoder=scale(minus(q,ready),degrees).map(quantize);
    if(input.ready) returning=true;
    if(returning) {
      check(!input.receipt,"Late receipt");
      previous=previous.map((v,j)=>update("coordinated",[origin[j]],[v],[encoder[j]])[0]);
    } else {
      check(input.receipt && input.receipt.length===5,"Missing receipt");
      previous=input.receipt;
    }
    return {issued:previous,encoder};
  },sign,swap);
});
