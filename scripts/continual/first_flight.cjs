"use strict";
// CL735. Same direct inverse throughout. One provisional request can
// bridge an observation gap, but cannot advance the optical flight count.
const {createInterface}=require("node:readline");
const {episode,request}=require("./exposure_motor.cjs");
const {Preview,ForecastRecovery}=require("./rebound_preview.cjs");
const {Direction}=require("./pitch_bias.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function opening(effect,now) {
  if(!effect.last || effect.count || effect.open) return;
  const {time,incoming}=effect.last,index=Math.round(time*30);
  if(index<=0 || index+1>=effect.history.length || time>=now) return;
  const speed=(effect.history[index+1]-effect.history[index-1])*15;
  const rise=speed+.8*(speed-incoming),next=time+2*rise/gravity;
  if(rise>.25 && next>now && next-now<14/30) {
    const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
    effect.open={at:now,index,rise,time:next,effort:clamp(frame+effect.slope()*(-rise-frame),-.45,.45)};
  }
}

class Flight extends ForecastRecovery {
  constructor(effect,sense) {
    super(effect);
    this.sense=sense;
    this.initial=request();
  }
  route(response,j) {
    const e=this.effect, c=e.count?e.cue:e.open;
    if(!response && c && j>=Math.round(c.at*60)) {
      const {vx,vy,early_y}=e.view;
      const x=this.sense && e.count<2?vx??0:0;
      let y=0;
      if(this.sense) {
        if(!e.count) y=vy??0;
        else y=(e.count===1?early_y:null)??c.y??0;
      }
      const ask=e.count?this.response:this.initial;
      response=ask(j,{time:c.time-.050,velocity:[x,y,-c.rise]},c.effort);
    }
    if(!response || !e.bias) return response;
    const [position,velocity,h]=response;
    return [position.map((v,i)=>i>=1 && i<=3?v+e.bias/3:v),velocity,h];
  }
}

function create(role,swap) {
  check(["lead","early","sense","both","fixed","cold"].includes(role),"Unknown condition");
  const sense=!["lead","early"].includes(role);
  const early=!["lead","sense"].includes(role);
  const e=sense?new Direction(role==="fixed"?"fixed":"online"):new Preview("lead");
  const observe=e.observe.bind(e);
  e.observe=(now,q,fit)=>{
    if(fit && sense) {
      const {vx,vy,early_y}=e.view;
      // Only replace a missing across-axis estimate on the current
      // approach. Do not reuse a previous slope after a later flight.
      if(e.count===0 || (e.count===1 && !e.cue)) {
        if(vx!=null) fit.velocity[0]=vx;
        if(vy!=null) fit.velocity[1]=vy;
      } else if(e.count===1 && early_y!=null) fit.velocity[1]=early_y;
    }
    const result=observe(now,q,fit);
    if(early) opening(e,now);
    return result;
  };
  const actor=new Flight(e,sense);
  const motor=episode(role==="cold"?"cold":"clock",e,undefined,actor,swap);
  return obs=>{
    e.view=obs.drift;
    const out=motor(obs);
    return {...out,opening:e.open??null};
  };
}
module.exports={create,opening,Flight};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.name,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
