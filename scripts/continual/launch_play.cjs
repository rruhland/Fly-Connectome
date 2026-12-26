"use strict";
// CL1180. Recalculate only the provisional second deadline after the first swing.
require("./opening_drive.cjs");
const player=require("./remount_play.cjs");
const {Joint}=require("./joint_moments.cjs");
const {lever}=require("./face_response.cjs");
const {derivative}=require("./face_policy.cjs");
const {check,dot,arr}=require("./action_identity.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const filters=require("../../artifacts/cl758_table_tool/prior.json").map(derivative);
const taps=filters[0].map((_,j)=>filters.reduce((s,f)=>s+f[j],0)/filters.length);

function speed(z,age,w,history) {
  const next=w.map((v,i)=>dot(v.slice(1),history[i].slice(0,7)));
  const rates=[.030*dot(lever,next)];
  for(let i=z.length-1;i>0;i--)rates.push(.030*(z[i]-z[i-1]));
  return dot(taps,taps.map((_,j)=>{
    const at=age+.5+j,k=Math.floor(at),a=at-k;
    if(k+1>=rates.length)return 0;
    return rates[k]*(1-a)+rates[k+1]*a;
  }));
}

const receipt=Joint.prototype.receipt;
let z,origin,include;
Joint.prototype.receipt=function(issued){
  const e=this.effect,now=e.tick/60,req=e.last;
  if(e.count || !e.open || !req || req.time>now+1e-9)return receipt.call(this,issued);
  const read=this.readout;
  this.readout=(w,u,q,h,pitch,demand)=>{
    if(!this.revision){
      const v=speed([...z,dot(lever,q)+origin],30*(now-req.time),w,u);
      const ratio=e.open.ratio;
      const launch=-ratio*req.incoming+(include?(1+ratio)*v:0);
      const time=req.time+2*launch/gravity;
      this.revision={v,time,include,at:now};
    }
    const revised=(this.revision.time-now)*30;
    const left=revised>0 && revised<14?revised:h;
    return {...read(w,u,q,left,pitch,demand),revision:this.revision,h:left};
  };
  try{return receipt.call(this,issued);}
  finally{this.readout=read;}
};
function run(role,sample){
  const out=player.run(role,sample);
  if(role && !role.pause){
    check(typeof role.drive==="boolean","Missing velocity choice");
    include=role.drive;
    origin=dot(lever,out.origin.slice(1,4));
    z=[];
  }else if(!role)z.push(dot(lever,out.encoder));
  return out;
}
module.exports={run,speed};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
