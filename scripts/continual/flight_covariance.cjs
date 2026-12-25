"use strict";
// CL1034. The two phases have zero mean. Only their covariance is used.
const {listenReadout}=require("./second_deadline.cjs");
const {arr,check}=require("./action_identity.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function rhythm(e,treatment) {
  check(["target","broad"].includes(treatment),"Unknown frequency");
  const target=Math.sqrt(2*gravity*.16);
  const v=e.count?(e.cue?.rise??-e.last.incoming):e.open.rise;
  return 60*(treatment==="target" || !(v>.25)?target:v)/gravity;
}

function update({control,treatment},original,args) {
  const {condition}=require("./motion_prior.cjs");
  const [,,w,history,,h,aim,demand]=args;
  const period=rhythm(control.effect,treatment);
  const lags=arr(Math.ceil(h)+1,k=>{
    const c=k ? .5*Math.cos(2*Math.PI*k/period) : 1;
    return [[c,0,0],[0,c,0],[0,0,c]];
  });
  const base=original(...args);
  const result=condition(lags,w,h,history.map(v=>v[0]),{...base,aim,demand});
  return {...result,period,raw:base.change};
}
module.exports={rhythm,update};
if(require.main===module) listenReadout(update);
