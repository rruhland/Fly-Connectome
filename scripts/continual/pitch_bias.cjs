"use strict";
// CL731. Learn posture error at retrospectively inferred crossings. Neither
// the impact events nor the real-valued plant angles enter this actor.
const {createInterface}=require("node:readline");
const {Preview,ForecastRecovery}=require("./rebound_preview.cjs");
const {create:original}=require("./motion_credit.cjs");
const {episode,request}=require("./exposure_motor.cjs");
const {pose,degrees}=require("./delayed_contacts.cjs");
const {check,minus,add}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const pitch=q=>q[1]+q[2]+q[3];

class Direction extends Preview {
  constructor(mode) {
    super(mode);
    this.positions=[];
    this.asked=request();
    this.n=0;
    this.pitchSum=0;
    this.bias=0;
  }
  observe(now,q,fit) {
    this.positions.push(q);
    const effort=super.observe(now,q,fit);
    if(fit) {
      const target=this.asked(this.tick,fit,effort);
      if(target) {
        this.previous=pitch(target[0])+this.bias;
        this.incoming=fit.velocity[1];
      }
    }
    const cue=this.cue;
    if(cue && cue.at===now && this.previous!=null) {
      const t=this.last.time*30,i=Math.floor(t);
      check(i>=0 && i+1<this.positions.length,"Unavailable angle");
      const a=this.positions[i],at=add(a,minus(this.positions[i+1],a),t-i);
      const normal=pose(at).slice(3);
      cue.y=this.incoming+(cue.rise-this.last.incoming)*normal[1]/normal[2];
      cue.error=this.previous-pitch(at);
      this.pitchSum+=cue.error;
      this.n++;
      const b=this.pitchSum/this.n;
      const sign=this.mode==="reverse"?-1:1;
      this.bias=this.mode==="direction"?0:this.mode==="fixed"?2/degrees:clamp(sign*b,-3/degrees,3/degrees);
      cue.bias=this.bias;
    }
    return effort;
  }
  report() {
    return {...super.report(),bias:this.bias,observations:this.n};
  }
}

class Orient extends ForecastRecovery {
  route(response,j) {
    const {cue,bias}=this.effect;
    if(!response && cue && j>=Math.round(60*cue.at))
      response=this.response(j,{time:cue.time-.050,velocity:[0,cue.y??0,-cue.rise]},cue.effort);
    if(!response || !bias) return response;
    const [goal,velocity,h]=response;
    return [goal.map((v,i)=>i>=1 && i<=3?v+bias/3:v),velocity,h];
  }
}

function create(role,swap) {
  if(["base","lead"].includes(role)) return original(role,swap);
  check(["direction","online","fixed","reverse","cold"].includes(role),"Unknown comparison");
  const effect=new Direction(role);
  return episode(role==="cold"?"cold":"clock",effect,undefined,new Orient(effect),swap);
}
module.exports={create,Orient,Direction};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.name,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
