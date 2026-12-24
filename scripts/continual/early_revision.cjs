"use strict";
// CL794. Replace only the opening estimate before optical confirmation.
const {createInterface}=require("node:readline");
const {Direction}=require("./pitch_bias.cjs");
const {Joint}=require("./joint_moments.cjs");
const {opening}=require("./first_flight.cjs");
const {policy}=require("./exposure_motor.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {wrap}=require("./lift_interval.cjs");
const {clamp}=require("./execution_memory.cjs");
const {prior}=require("./tool_prior.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check,minus,scale}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

const {revise}=require("./repeated_ball.cjs");

class Rising {
  constructor() { this.prev=null; this.seen=0; this.done=false; }
  accept(samples,enabled) {
    for(const p of samples) {
      const prev=this.prev;
      this.prev=p;
      if(!enabled || this.done || !prev || !p || p.vz<=0) continue;
      const dt=p.t-prev.t;
      if(!(dt>0 && dt<=.085)) continue;
      if(this.seen++===0 || prev.vz<=0) continue;
      this.done=true;
      const v=p.vz-.5*gravity*dt;
      const sq=v*v+2*gravity*(p.z-.026);
      if(sq<=0) return null;
      const remaining=(v+Math.sqrt(sq))/gravity;
      return remaining>0?p.t-1/30+remaining:null;
    }
    return null;
  }
}

function actor(role,memory) {
  check(["plain","fresh","carry"].includes(role),"Unknown role");
  const surface=new Surface("encoder"),e=new Direction("direction");
  surface.coef=prior;
  const observe=e.observe.bind(e);
  let initial=null,lesson=null,current=memory;
  const rise=new Rising();
  let batch=[],revision=null;
  e.observe=(now,q,fit)=>{
    if(fit && (!e.count || (e.count===1 && !e.cue))) {
      fit.velocity[0]=e.view.vx??0;
      fit.velocity[1]=e.view.vy??0;
    } else if(fit && e.count===1 && e.view.early_y!=null) fit.velocity[1]=e.view.early_y;
    const v=observe(now,q,fit);
    opening(e,now);
    if(!initial && e.open) {
      initial=e.open;
      if(role==="carry") e.open=revise(initial,current,e.slope());
    }
    if(!e.count) {
      const time=rise.accept(batch,!!initial);
      if(time!==null && time>now && role!=="plain") {
        const delta=clamp(time-initial.time,-2/30,2/30);
        const changed=revise(initial,delta,e.slope());
        if(changed!==initial && changed.time>now) {
          revision={at:now,time,delta};
          e.open=changed;
        }
      }
    }
    if(e.count===1 && e.label && initial && lesson===null) {
      lesson={at:now,time:e.last.time,delta:clamp(e.last.time-initial.time,-2/30,2/30)};
      if(role==="carry") current=lesson.delta;
    }
    return v;
  };
  let view;
  const control=new Joint(e,"online",(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    const aim=view?clamp(-degrees*view.vy/(2*Math.sqrt(2*gravity*.16)),-4,4):pitch;
    return {...coupled(surface,bank,w,history,angle,h,aim,demand),demand,aim};
  });
  const act=policy("clock",e,undefined,control);
  function run(obs,q) {
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    batch=obs.samples;
    e.view=obs.drift;
    view=obs.shaft;
    control.note=null;
    const out=act(obs,q);
    return {...out,opening:e.open??null,readout:control.note,initial,lesson,revision};
  }
  return {run,save:()=>current};
}
module.exports={actor,Rising};
if(require.main===module) {
  let controller,run;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role && role!=="save") {
      controller=actor(role.role,role.memory);
      run=wrap(controller.run,role.sign,role.swap);
    }
    process.stdout.write(JSON.stringify(role==="save"?controller.save():run(sample))+"\n");
  });
}
