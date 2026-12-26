"use strict";
// CL1216. Surface movement affects the next arrival, even on the first approach.
const player=require("./first_balance.cjs");
const {Joint}=require("./joint_moments.cjs");
const {check,dot}=require("./action_identity.cjs");
const {lever}=require("./face_response.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
let measure,heights;
const before=Joint.prototype.before;
Joint.prototype.before=function(action,q){
  before.call(this,action,q);
  heights.set(this.effect.tick,dot(lever,this.angle));
};
function revision(e,values,feedback){
  const now=e.tick/60;
  if(e.count || !e.open || !e.last || e.open.time<=now)return;
  const center=2*Math.round(30*e.last.time);
  const seen=feedback && values.has(center+2) && values.has(center-2);
  const speed=seen ? .015*(values.get(center+2)-values.get(center-2)):e.last.effort;
  const time=e.open.time+2*(1+e.open.ratio)*speed/gravity;
  if(time>now && time-now<14/30)return {time,speed,seen,center};
}
const receive=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued){
  const e=this.effect,base=e.open,update=revision(e,heights,measure);
  if(!update)return receive.call(this,issued);
  e.open={...base,time:update.time};
  try{
    const out=receive.call(this,issued);
    check(this.note,"Missing updated request");
    this.note.revision=update;
    return out;
  }finally{e.open=base;}
};
function run(role,sample){
  if(role && !role.pause){
    check(role.lift && typeof role.measure==="boolean","Missing feedback condition");
    heights=new Map();
    measure=role.measure;
  }
  return player.run(role,sample);
}
module.exports={revision,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
