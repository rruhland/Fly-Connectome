"use strict";
// CL1205. Reshare the current increment, keeping two contact moments fixed.
const player=require("./mixed_install.cjs");
const {Joint,effects}=require("./joint_moments.cjs");
const {derivative}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {dot,check}=require("./action_identity.cjs");
const filters=require("../../artifacts/cl758_table_tool/prior.json").map(derivative);
const mean=filters[0].map((_,i)=>filters.reduce((s,v)=>s+v[i],0)/filters.length);
function moments(w,h){
  const pitch=w.map(v=>effects(v,h)[0]);
  const rate=w.map((v,j)=>{
    const filtered=Array.from({length:v.length+mean.length-1},(_,i)=>
      mean.reduce((s,a,k)=>s+a*(v[i-k]??0),0));
    return effects(filtered,h)[1]*lever[j]*.030;
  });
  return {pitch,rate};
}

function balance(w,history,h,requested){
  const {pitch,rate}=moments(w,h);
  const axis=[0,1,2].map(j=>pitch[(j+1)%3]*rate[(j+2)%3]-pitch[(j+2)%3]*rate[(j+1)%3]);
  const scale=Math.max(...axis.map(Math.abs));
  if(scale<1e-10)return {change:requested.slice(),cost:0,saved:0};
  const n=axis.map(x=>x/scale);
  let a=0,b=0,c=0;
  w.forEach((v,j)=>{
    // Motion already underway comes from accepted increments only.
    let last=dot(v,history[j]),slope=0;
    for(let k=0;k<v.length;k++){
      const q=v[k]*requested[j]+history[j].reduce((s,x,i)=>s+x*(v[k+i+1]??0),0);
      const r=v[k]*n[j];
      a+=(r-slope)**2;
      b+=(r-slope)*(q-last);
      c+=(q-last)**2;
      last=q;slope=r;
    }
  });
  const d=a>0?clamp(-b/a,-step,step):0;
  const change=requested.map((x,i)=>x+n[i]*d);
  check(Math.abs(dot(pitch,change)-dot(pitch,requested))<1e-10 &&
        Math.abs(dot(rate,change)-dot(rate,requested))<1e-10,"Moment drift");
  return {change,cost:c,saved:-d*(2*b+a*d)};
}
const receive=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued){
  const drive=this.readout;
  this.readout=(w,history,angle,h,...rest)=>{
    const out=drive(w,history,angle,h,...rest);
    const {change,cost,saved}=balance(w,history,h,out.change);
    return {...out,change,balance:{cost,saved,original:out.change}};
  };
  try{return receive.call(this,issued);}
  finally{this.readout=drive;}
};
module.exports={balance,moments};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
