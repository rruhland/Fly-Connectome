"use strict";
// CL886. Read out only the next increment, given a previous increment and
// requested movement. The prior is a table of lagged cross-correlations.
const {columns,create}=require("./rebound_power.cjs");
const {solve,dot}=require("./desk_response.cjs");
const {arr,check,minus}=require("./action_identity.cjs");
const {listen}=require("./response_controls.cjs");

function condition(lags,w,h,prev,base) {
  const n=Math.ceil(h);
  check(n>0 && n<lags.length,"Horizon outside prior");
  const {rows}=columns(w,h);
  const residual=minus([base.aim,...base.pending.slice(1).map(()=>base.demand)],base.pending);
  const b=[...prev,...residual];
  const ridge=[0,0,0,.35**2,...residual.slice(1).map(()=>.016**2*(residual.length-1))];
  const gram=ridge.map((a,i)=>arr(b.length,j=>i===j?a:0));
  const current=arr(3,()=>null);
  // Add contributions directly to the 8-dimensional observation covariance.
  const x=arr(3*(n+1),i=>i<3?arr(b.length,j=>+(i===j)):
    [0,0,0,...rows[(i%3)*n+Math.floor(i/3)-1]]);
  for(let i=0;i<x.length;i++) {
    const cov=arr(b.length,()=>0);
    for(let j=0;j<x.length;j++) {
      const k=Math.floor(i/3)-Math.floor(j/3);
      const a=k>=0?lags[k][i%3][j%3]:lags[-k][j%3][i%3];
      for(let u=0;u<b.length;u++) cov[u]+=a*x[j][u];
    }
    if(i>=3 && i<6) current[i-3]=cov;
    for(let u=0;u<b.length;u++) for(let v=0;v<b.length;v++)
      gram[u][v]+=x[i][u]*cov[v];
  }
  const y=solve(gram,b);
  return {...base,prev,change:current.map(c=>dot(c,y))};
}

function build(header) {
  return create({...header,method:"plain",memory:null},control=>{
    const read=control.readout;
    control.readout=(w,history,angle,h,...args)=>{
      const base=read(w,history,angle,h,...args);
      return condition(header.lags,w,h,history.map(v=>v[0]),base);
    };
  });
}
module.exports={condition,build};
if(require.main===module) listen(build);
