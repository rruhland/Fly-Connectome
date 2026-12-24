"use strict";
// CL825. Condition on lift before enforcing an interval of acceptable angles.
const {createInterface}=require("node:readline");
const {create}=require("./tool_update.cjs");
const {configure:departure}=require("./departure_clock.cjs");
const {coupled}=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {arr,check,dot}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const {clamp}=require("./execution_memory.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const taps=bank.map(derivative);

function freePitch(out,w,h) {
  const cross=taps.map(()=>0);
  const cov=taps.map((_,i)=>taps.map((_,j)=>i===j?.016**2*taps.length:0));
  for(let i=0;i<3;i++) {
    const lift=taps.map(t=>arr(w[i].length+t.length-1,k=>dot(t,t.map((_,j)=>w[i][k-j]??0))));
    for(let k=0;k<h;k++) {
      const a=effects(w[i],h-k)[0];
      const row=lift.map(t=>effects(t,h-k)[1]*lever[i]*.030);
      row.forEach((x,j)=>{
        cross[j]+=a*x;
        row.forEach((y,l)=>cov[j][l]+=x*y);
      });
    }
  }
  const weights=solve(cov,out.pending.slice(1).map(v=>out.demand-v));
  return out.pending[0]+dot(cross,weights);
}

function bounds(y,vy,h) {
  const distance=y+(h/30+.36)*vy;
  const degrees=180/Math.PI/(.36*3.54);
  return [-.056,.056].map(edge=>clamp((edge-distance)*degrees,-4,4));
}

function actor(header) {
  check(header.role==="region","Unknown action");
  let view=null,vz=null;
  const tick=create({...header,role:"unchanged"},(e,past,live,control)=>{
    departure("departure",e,past,live);
    const read=control.readout;
    control.readout=(w,history,angle,h,pitch,speed)=>{
      const out=read(w,history,angle,h,pitch,speed);
      if(!view || !(e.count>=2 || (e.count===1 && e.cue))) return out;
      const vy=e.cue && vz<0 ? (e.cue.y??view.vy) : view.vy;
      const [lo,hi]=bounds(view.y,vy,h);
      const free=freePitch(out,w,h);
      const aim=clamp(free,lo,hi);
      return {...out,region:{lo,hi,free,original:out.aim,vy},aim,
              ...coupled(live,bank,w,history,angle,h,aim,out.demand)};
    };
  });
  return sample=>{
    if(sample.obs) {
      view=sample.obs.shaft;
      for(const p of sample.obs.samples) if(p) vz=p.vz;
    }
    return tick(sample);
  };
}
module.exports={freePitch,bounds,actor};
if(require.main===module) {
  let tick;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) tick=actor(role);
    process.stdout.write(JSON.stringify(tick(sample))+"\n");
  });
}
