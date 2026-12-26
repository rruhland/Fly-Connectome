"use strict";
// CL1209. Independent timing of the two constraints on the current command.
const common=require("./common_lift.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const {effects,Joint}=require("./joint_moments.cjs");
const {arr,check,minus,dot}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const ordinary=common.coupled;
let advance=false,both=false;

function separate(surface,filters,w,history,angle,h,pitch,speed,lead,whole){
  const v=h-lead,a=whole?v:h;
  check(v>0 && v<=h,"Invalid speed time");
  const taps=filters.map(derivative);
  const goal=[pitch,...taps.map(()=>speed)];
  const motion=[angle.reduce((x,y)=>x+y,0),...taps.map(t=>pending(surface,t,w,history,v))];
  const gram=goal.map((_,i)=>goal.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*taps.length));
  const first=w.map((row,i)=>{
    const lift=taps.map(t=>arr(row.length+t.length-1,k=>dot(t,t.map((_,j)=>row[k-j]??0))));
    let now;
    for(let k=0;k<a;k++){
      const x=[effects(row,a-k)[0],...lift.map(f=>effects(f,v-k)[1]*lever[i]*.030)];
      x.forEach((p,l)=>x.forEach((q,m)=>gram[l][m]+=p*q));
      if(!k)now=x;
    }
    history[i].forEach((du,k)=>{motion[0]+=du*(effects(row,a+k+1)[0]-effects(row,k+1)[0]);});
    return now;
  });
  const coeff=solve(gram,minus(goal,motion));
  return {pending:motion,change:first.map(x=>dot(x,coeff)),angleTime:a,speedTime:v};
}
common.coupled=(...args)=>advance?separate(...args,Math.min(1,args[5]/2),both):ordinary(...args);
const player=require("./mixed_install.cjs");
const receive=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued){
  const e=this.effect;
  advance=!!(e.count>=2 || (e.count===1 && e.cue));
  try{return receive.call(this,issued);}finally{advance=false;}
};
function run(role,sample){
  if(role && !role.pause){
    check(typeof role.both==="boolean","Missing timing condition");
    both=role.both;
  }
  return player.run(role,sample);
}
module.exports={separate,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
