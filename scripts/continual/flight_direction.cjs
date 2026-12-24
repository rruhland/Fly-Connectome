"use strict";
// CL797. The available shaft estimate can describe the approaching ball
// even after a provisional cue predicts the change to the next flight.
const {Direction}=require("./pitch_bias.cjs");
const {Joint}=require("./joint_moments.cjs");
const {opening}=require("./first_flight.cjs");
const {policy}=require("./exposure_motor.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {listen,wrap}=require("./lift_interval.cjs");
const {clamp}=require("./execution_memory.cjs");
const {prior}=require("./tool_prior.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check,minus,scale}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const aimFor=v=>clamp(-degrees*v/(2*Math.sqrt(2*gravity*.16)),-4,4);

function choose(role,e,vz,view,pitch) {
  const stale=!!(e.count===1 && e.cue && view && vz<0);
  const original=view?aimFor(view.vy):pitch;
  if(!stale || role==="plain") return {stale,aim:original,original};
  check(Number.isFinite(e.cue.y),"Missing predicted direction");
  return {stale,aim:role==="zero"?0:aimFor(e.cue.y),original};
}

function actor(role,calibration=null,configure=null) {
  check(["plain","zero","impulse"].includes(role),"Unknown role");
  const surface=new Surface("encoder"),e=new Direction("direction");
  surface.coef=prior;
  const observe=e.observe.bind(e);
  e.observe=(now,q,fit)=>{
    if(fit && (!e.count || (e.count===1 && !e.cue))) {
      fit.velocity[0]=e.view.vx??0;
      fit.velocity[1]=e.view.vy??0;
    } else if(fit && e.count===1 && e.view.early_y!=null) fit.velocity[1]=e.view.early_y;
    const v=observe(now,q,fit);
    opening(e,now);
    return v;
  };
  let view,vz=null;
  const control=new Joint(e,"online",(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    const choice=choose(role,e,vz,view,pitch);
    if(calibration) {
      choice.offset=calibration(e);
      choice.aim-=choice.offset;
    }
    return {...coupled(surface,bank,w,history,angle,h,choice.aim,demand),demand,...choice};
  });
  if(configure) configure(control);
  const act=policy("clock",e,undefined,control);
  return (obs,q)=>{
    for(const p of obs.samples) if(p) vz=p.vz;
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    e.view=obs.drift;
    view=obs.shaft;
    control.note=null;
    const out=act(obs,q);
    return {...out,opening:e.open??null,readout:control.note};
  };
}
module.exports={choose,actor,aimFor};
if(require.main===module) listen(({role,sign,swap})=>wrap(actor(role),sign,swap));
