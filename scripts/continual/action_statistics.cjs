"use strict";
// CL838. Propagate the covariance of the outcomes, never construct a trajectory.
const {listen}=require("./first_desk.cjs");
const {arr,check,dot,minus}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {derivative}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json").map(derivative);
const model=require("../../artifacts/cl838_action_statistics/prior.json");

function select(out,w,history,h,{A,Q}) {
  const gap=minus([out.aim,...bank.map(()=>out.demand)],out.pending);
  const cov=gap.map((_,j)=>gap.map((_,k)=>j!==k?0:j===0?.35**2:.016**2*bank.length));
  const lift=bank.map(t=>w.map(a=>arr(a.length+t.length-1,j=>
    dot(t,t.map((_,l)=>a[j-l]??0)))));
  // D is the sensitivity of the outcome to an innovation k reads ahead.
  // The accumulator only needs the preceding D and the outcome covariance.
  let D=gap.map(()=>[0,0,0]);
  let gain;
  for(let k=Math.ceil(h)-1;k>=0;k--) {
    D=D.map((row,j)=>arr(3,i=>{
      const x=j===0?effects(w[i],h-k)[0]:effects(lift[j-1][i],h-k)[1]*lever[i]*.030;
      return x+dot(row,A.map(v=>v[i]));
    }));
    gain=D.map(row=>Q.map(v=>dot(v,row)));
    for(let j=0;j<D.length;j++) for(let i=0;i<D.length;i++) cov[j][i]+=dot(gain[j],D[i]);
  }
  const old=history.map(v=>v[0]);
  const mean=A.map(v=>dot(v,old));
  const z=solve(cov,minus(gap,D.map(v=>dot(v,mean))));
  return mean.map((x,i)=>x+dot(z,gain.map(v=>v[i])));
}

function configure(control) {
  const read=control.readout;
  control.readout=(w,history,angle,h,pitch,speed)=>{
    const out=read(w,history,angle,h,pitch,speed);
    return {...out,change:select(out,w,history,h,model)};
  };
}
module.exports={select,configure};
if(require.main===module) listen(k=>{check(k==="markov","Unknown arm");return configure;});
