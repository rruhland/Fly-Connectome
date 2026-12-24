"use strict";
// CL818. Only the forecast of the next arrival changes. Use motion that
// has already been observed by the current public cue.
const {createInterface}=require("node:readline");
const {create}=require("./tool_update.cjs");
const {check,dot}=require("./action_identity.cjs");
const {prior}=require("./tool_prior.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function correction(c,role,learned,live) {
  const i=c.index;
  check(i>=1 && i+1<live.z.length,"Missing public encoder");
  const coef=role==="table"?prior:role==="rotatedTool"?learned.slice(4).concat(learned.slice(0,4)):learned;
  const height=j=>live.z[j]+dot(coef,live.changes(j));
  const speed=.015*(height(i+1)-height(i-1));
  const delta=role==="advance"?-1/30:2*(1+c.ratio)*(speed-c.speed)/gravity;
  const proposed=c.time+delta;
  return {...c,rawTime:c.time,bladeSpeed:speed,delta,
    time:proposed>c.at && proposed-c.at<14/30?proposed:c.time};
}

function configure(role,e,past,live) {
  check(["departure","table","rotatedTool","advance"].includes(role),"Unknown role");
  const observe=e.observe.bind(e);
  e.observe=(now,q,fit)=>{
    const result=observe(now,q,fit);
    if(e.cue && e.cue.at===now) e.cue=correction(e.cue,role,past.coef,live);
    return result;
  };
}
module.exports={correction,configure};
if(require.main===module) {
  let tick;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) tick=create({...role,role:"unchanged"},configure.bind(null,role.role));
    process.stdout.write(JSON.stringify(tick(sample))+"\n");
  });
}
