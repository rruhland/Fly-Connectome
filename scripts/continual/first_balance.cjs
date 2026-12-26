"use strict";
// CL1214. Condition the same increment on an earlier surface speed too.
const common=require("./common_lift.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const {effects,Joint}=require("./joint_moments.cjs");
const {arr,check,minus,dot}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const ordinary=common.coupled;
let first,lift;

function balance(surface,filters,w,history,angle,h,pitch,speed,early) {
  const {at,rate}=early;
  check(at>0 && at<h,"Invalid order");
  const taps=filters.map(derivative);
  const goals=[pitch,...taps.map(()=>speed),...taps.map(()=>rate)];
  const motion=[angle.reduce((a,b)=>a+b),...[h,at].flatMap(t=>taps.map(f=>pending(surface,f,w,history,t)))];
  const gram=goals.map((_,i)=>goals.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*taps.length));
  const cross=w.map((row,i)=>{
    const responses=taps.map(f=>arr(row.length+f.length-1,k=>dot(f,f.map((_,j)=>row[k-j]??0))));
    let current;
    for(let k=0;k<h;k++) {
      const x=[effects(row,h-k)[0],...[h,at].flatMap(t=>responses.map(v=>effects(v,t-k)[1]*lever[i]*.030))];
      x.forEach((p,l)=>x.forEach((q,m)=>gram[l][m]+=p*q));
      if(!k)current=x;
    }
    history[i].forEach((du,k)=>{motion[0]+=du*(effects(row,h+k+1)[0]-effects(row,k+1)[0]);});
    return current;
  });
  const coeff=solve(gram,minus(goals,motion));
  return {pending:motion,change:cross.map(row=>dot(row,coeff)),early};
}
common.coupled=(...args)=>first?balance(...args,first):ordinary(...args);
const player=require("./mixed_install.cjs");
const receive=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued){
  const e=this.effect;
  if(!e.count && e.last && e.open && e.last.time>e.tick/60)
    first={at:(e.last.time-e.tick/60)*30,rate:lift?e.last.effort:0};
  try{return receive.call(this,issued);}finally{first=null;}
};
function run(role,sample){
  if(role && !role.pause){
    check(typeof role.lift==="boolean","Missing opening condition");
    lift=role.lift;
  }
  return player.run(role,sample);
}
module.exports={balance,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
