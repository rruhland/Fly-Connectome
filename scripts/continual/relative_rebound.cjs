"use strict";
// CL1080. Correct a provisional rebound from public motion before steering.
const {Preview}=require("./rebound_preview.cjs");
const {lever}=require("./face_response.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {quantize,clamp}=require("./execution_memory.cjs");
const {check,dot}=require("./action_identity.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const observe=Preview.prototype.observe;
let flight;

function revise(cue,request,previous,z,model,now,slope){
  const {mode,kernel}=model;
  const i=cue.index,j=Math.round(previous*30);
  check(j>=0 && j<i && i+1<z.length,"Missing public motion");
  function bend(t) {
    let x=0;
    for(let k=0;k<kernel.length && k<t;k++)x+=kernel[k]*(z[t-k]-z[t-k-1]);
    return x;
  }
  const duration=request.time-previous;
  const speed=mode==="incoming"?cue.speed:cue.speed+15*(bend(i+1)-bend(i-1));
  const incoming=mode==="speed"?-request.incoming:gravity*duration/2-(z[i]+bend(i)-z[j])/duration;
  const rise=speed+cue.ratio*(speed+incoming);
  const time=request.time+2*rise/gravity;
  if(!(rise>.25 && time>now && time-now<14/30))return cue;
  const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
  const effort=clamp(frame+slope*(-rise-frame),-.45,.45);
  return {...cue,speed,rise,time,effort,adjusted:{incoming,before:cue}};
}

Preview.prototype.observe=function(now,q,fit){
  this.height??=[];
  this.height.push(.001*dot(lever,lever.map((_,i)=>quantize((q[i+1]-ready[i+1])*degrees))));
  const old=this.last;
  const value=observe.call(this,now,q,fit);
  if(this.label)this.originTime=old.time;
  if(this.cue?.at===now && flight.mode!=="prior")
    this.cue=revise(this.cue,this.last,this.originTime,this.height,flight,now,this.slope());
  return value;
};
const {step}=require("./unbroken_response.cjs");
function run(role,sample){
  if(role?.pause)flight=null;
  if(role && !role.pause)flight=role.flight;
  return step(role,sample);
}
module.exports={revise,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
