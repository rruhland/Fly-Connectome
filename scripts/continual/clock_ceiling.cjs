"use strict";
// CL843. Assisted exact timing for the predictor. Leave host receipts alone.
const {listen}=require("./first_desk.cjs");
const {check}=require("./action_identity.cjs");

function adjust(effect,age) {
  check(age>=.04 && age<=.06,"Invalid assisted clock");
  const observe=effect.observe.bind(effect);
  effect.observe=(now,q,fit)=>{
    if(fit) fit.time+=1/30-age;
    return observe(now,q,fit);
  };
}
module.exports={adjust};
if(require.main===module) listen(age=>control=>adjust(control.effect,age));
