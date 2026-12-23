"use strict";
// CL724. The forecast is not a confirmed sample. Only actual images can
// update encounter counts, grant permission or extend the observation clock.
const {createInterface}=require("node:readline");
const {episode,request}=require("./exposure_motor.cjs");
const {Response}=require("./impact_receipt.cjs");
const {Recover}=require("./recovery.cjs");
const {clamp}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

class Preview extends Response {
  constructor(mode) {
    super("online");
    this.mode=mode;
    this.ratio=null;
    this.cue=null;
    this.revised=0;
  }
  observe(now,q,fit) {
    this.tick=Math.round(now*60);
    const effort=super.observe(now,q,fit);
    if(this.label) {
      this.cue=null;
      if(this.ratio===null) {
        const {incoming,outgoing,measured}=this.label;
        if(measured-incoming>.25)
          this.ratio=clamp((outgoing-measured)/(measured-incoming),.4,1.05);
      }
    }
    if(!this.count || !this.last || this.ratio===null || this.revised===this.count) return effort;
    const {time,incoming}=this.last,i=Math.round(time*30);
    if(i>0 && i+1<this.history.length && now>time) {
      this.revised=this.count;
      const speed=this.mode==="still"?0:(this.history[i+1]-this.history[i-1])*15;
      const ratio=this.mode==="constant" ? .8 : this.mode==="reverse" ? 1.6-this.ratio : this.ratio;
      const rise=speed+ratio*(speed-incoming), next=time+2*rise/gravity;
      if(rise>.25 && next>now && next-now<14/30) {
        const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
        this.cue={at:now,n:this.count,index:i,time:next,speed,rise,ratio,
          effort:clamp(frame+this.slope()*(-rise-frame),-.45,.45)};
      }
    }
    return effort;
  }
  report() {
    return {...super.report(),cue:this.cue,ratio:this.ratio};
  }
}

class ForecastRecovery extends Recover {
  constructor(effect) {
    super("proportional","original",gravity);
    this.effect=effect;
    this.response=request();
    this.live=false;
  }
  before(action,q) {
    super.before(action,q);
    this.tick=this.effect.tick-Number(this.live);
    this.live=true;
  }
  route(response,j,lead=0) {
    const {cue,mode}=this.effect;
    // Preserve the latest optical request until it expires. Remaining
    // interval is evaluated anew at every motor query.
    if(!response && mode!=="base" && cue && j>=Math.round(60*cue.at)) {
      response=this.response(j,{time:cue.time-lead,velocity:[0,0,-cue.rise]},cue.effort);
    }
    return response;
  }
  read(mem,s,response) {
    return super.read(mem,s,this.route(response,this.tick++));
  }
}

function create(role,swap) {
  check(["base","full","constant","reverse","still"].includes(role),"Unknown condition");
  const effect=new Preview(role);
  return episode("clock",effect,undefined,new ForecastRecovery(effect),swap);
}
module.exports={create,Preview,ForecastRecovery};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.name,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
