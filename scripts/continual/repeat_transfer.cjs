"use strict";
// CL962. Interpolate the learned covariance at the current optical rate.
const {arr,check}=require("./action_identity.cjs");
const {listenReadout}=require("./second_deadline.cjs");
const prior=require("../../artifacts/cl962_repeat_transfer/prior.json");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function stretch(lags,factor,n,shared) {
  return arr(n+1,i=>{
    const t=factor*i,k=Math.floor(t),v=t-k;
    const cov=arr(3,a=>arr(3,b=>(lags[k]?.[a][b]??0)*(1-v)+(lags[k+1]?.[a][b]??0)*v));
    if(!shared) return cov;
    const avg=(cov[0][0]+cov[1][1]+cov[2][2])/3;
    return arr(3,a=>arr(3,b=>a===b?avg:0));
  });
}
module.exports={stretch};
if(require.main===module) listenReadout(({control,treatment},original,args)=>{
  const {condition}=require("./motion_prior.cjs");
  check(["broad","unscaled","temporal"].includes(treatment),"Unknown comparison");
  const e=control.effect, [,,w,history,,h,aim,demand]=args;
  const v=e.count?(e.cue?.rise??-e.last.incoming):e.open.rise;
  const factor=treatment==="unscaled"?1:prior.scale/Math.max(4,60*v/gravity);
  const cov=stretch(prior.lags,factor,Math.ceil(h),treatment==="temporal");
  const base={...original(...args),aim,demand,factor};
  return condition(cov,w,h,history.map(a=>a[0]),base);
});
