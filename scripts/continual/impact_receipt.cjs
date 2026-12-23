"use strict";
// CL719. An online estimate of tool/ball response in the reciprocal frame.
const {createInterface}=require("node:readline");
const {episode}=require("./exposure_motor.cjs");
const {pose}=require("./delayed_contacts.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const table=-.05076930859376753;
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const speed=Math.sqrt(2*gravity*.16);

class Response {
  constructor(role) {
    this.role=role;
    this.mass=speed*speed;
    this.sum=table*this.mass;
    this.history=[];
    this.count=0;
    this.last=null;
    this.first=null;
  }
  slope() {
    if(this.role==="constant") return -(1-.8)/(1+.8);
    if(this.role==="frozen") return table;
    if(this.role==="reverse") return 2*table-this.sum/this.mass;
    return this.sum/this.mass;
  }
  observe(now,q,fit) {
    this.history.push(pose(q)[2]);
    this.label=null;
    if(!fit) return;
    const incoming=fit.velocity[2],previous=this.last;
    this.first??=incoming;
    if(previous && now>previous.time && fit.time>previous.time+5/60 &&
        previous.incoming<0 && incoming<0) {
      // Compare to the next inferred approach. No use of future readings.
      const i=Math.round(previous.time*30);
      if(i>=1 && i+1<this.history.length) {
        const measured=(this.history[i+1]-this.history[i-1])*15;
        const surface=this.role==="requested"?previous.effort:measured;
        const frame=(previous.incoming-incoming)/2;
        const x=previous.incoming-frame;
        this.sum+=x*(surface-frame);
        this.mass+=x*x;
        this.count++;
        this.label={now,index:i,measured,request:previous.effort,
                    incoming:previous.incoming,outgoing:-incoming};
      }
    }
    // CL448 moving-frame readout. Keep the original first-approach cue.
    const center=(incoming+speed)/2;
    const unconstrained=this.count?center+this.slope()*(incoming-center):-.052296059954611056*this.first;
    const effort=clamp(unconstrained,-.45,.45);
    this.last={time:fit.time,incoming,effort,capped:effort!==unconstrained};
    return effort;
  }
  report() {
    return {n:this.count,slope:this.slope(),label:this.label,request:this.last};
  }
}
module.exports={Response};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) {
      check(["clock","online","requested","frozen","constant","reverse"].includes(msg.role),"Unknown role");
      step=episode("clock",msg.role==="clock"?null:new Response(msg.role));
    }
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
