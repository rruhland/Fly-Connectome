"use strict";
// CL948. Add the change in predicted speed over one exchange to the
// pitch and speed constraints on the same direct increment as CL761.
const common=require("./common_lift.cjs");
const {effects}=require("./joint_moments.cjs");
const {derivative,pending}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const {solve}=require("./desk_response.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const original=common.coupled;
const slopes={negative:-3,flat:0,positive:3};

function read(slope,surface,filters,w,history,angle,h,pitch,speed) {
  check(Number.isFinite(slope) && h>0,"Invalid constraint");
  if(h<=.5) return original(surface,filters,w,history,angle,h,pitch,speed);
  const taps=filters.map(derivative);
  const targets=[pitch,...taps.map(()=>speed),...taps.map(()=>slope/30)];
  const underway=[angle.reduce((a,b)=>a+b),
    ...taps.map(t=>pending(surface,t,w,history,h)),
    ...taps.map(t=>pending(surface,t,w,history,h+.5)-pending(surface,t,w,history,h-.5))];
  const cov=targets.map((_,i)=>targets.map((_,j)=>i!==j?0:i===0?.35**2:
    taps.length*(i>taps.length?.032:.016)**2));
  const first=arr(3,i=>{
    const lift=taps.map(t=>arr(w[i].length+t.length-1,k=>
      dot(t,t.map((_,j)=>w[i][k-j]??0))));
    let current;
    for(let k=0;k<h+.5;k++) {
      const at=h-k;
      const v=(f,t)=>effects(f,t)[1]*lever[i]*.030;
      const x=[effects(w[i],at)[0],...lift.map(f=>v(f,at)),
        ...lift.map(f=>v(f,at+.5)-v(f,at-.5))];
      x.forEach((a,j)=>x.forEach((b,l)=>cov[j][l]+=a*b));
      if(!k) current=x;
    }
    history[i].forEach((du,k)=>{
      underway[0]+=du*(effects(w[i],h+k+1)[0]-effects(w[i],k+1)[0]);
    });
    return current;
  });
  const coeff=solve(cov,minus(targets,underway));
  return {pending:underway,change:first.map(x=>dot(x,coeff)),slope};
}
module.exports={read,slopes};
if(require.main===module) {
  const slope=slopes[process.env.CL948_ROLE];
  common.coupled=read.bind(null,slope);
  const {Plant}=require("./lag_probe.cjs"),advance=Plant.prototype.advance;
  const delay=process.env.CL902_LAG==="1";
  Plant.prototype.advance=function(sent) {
    if(delay && !this.steps.length) this.response=this.response.map(r=>[0,...r]);
    return advance.call(this,sent);
  };
  require("./active_ready.cjs");
}
