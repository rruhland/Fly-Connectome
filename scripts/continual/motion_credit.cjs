"use strict";
// CL726. One-step direct joint readout with an observed impulse response.
// Angles and differences use degrees at the issued-command clock.
const {createInterface}=require("node:readline");
const {episode}=require("./exposure_motor.cjs");
const {Preview,ForecastRecovery}=require("./rebound_preview.cjs");
const {Recover}=require("./recovery.cjs");
const {check,arr,minus,scale,stride}=require("./action_identity.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {clamp,step}=require("./execution_memory.cjs");
const {solve,accumulate,zeros,dot}=require("./desk_response.cjs");

class Motion {
  constructor() {
    const prior=[0,.25,.5,.25,0,0,0,0];
    this.weights=prior;
    this.A=arr(8,i=>arr(8,j=>i===j ? .25 : 0));
    this.b=scale(prior,.25);
    this.inputs=zeros(8);
    this.last=null;
  }
  observe(angle,learn) {
    if(this.last!==null && learn) {
      accumulate(this.A,this.b,this.inputs,angle-this.last);
      this.weights=solve(this.A,this.b);
    }
    this.last=angle;
  }
  accept(delta) {
    this.inputs.pop();
    this.inputs.unshift(delta);
  }
  influence(interval,weights=this.weights) {
    // Linear interpolation between mean velocities over completed read
    // intervals. Only received increments contribute to the pending term.
    const k=Math.floor(interval),f=interval-k;
    const coeff=i=>(1-f)*(weights[k-1+i]??0)+f*(weights[k+i]??0);
    return {gain:coeff(0),pending:dot(this.inputs,arr(8,i=>coeff(i+1)))};
  }
}

class Credit extends ForecastRecovery {
  constructor(effect,role) {
    super(effect);
    this.condition=role;
    this.axes=arr(5,()=>new Motion());
    this.correct=false;
  }
  before(action,q) {
    super.before(action,q);
    const angles=scale(minus(q,ready),degrees);
    this.axes.forEach((axis,i)=>axis.observe(angles[i],this.condition!=="frozen"));
    if(this.effect.cue) this.correct=true;
  }
  receipt(issued) {
    this.axes.forEach((axis,i)=>axis.accept(issued[i]-this.learner.sent[i]));
    super.receipt(issued);
  }
  read(mem,s,response) {
    const j=this.tick++;
    response=this.route(response,j,this.condition==="lead" ? .050 : 0);
    const raw=Recover.prototype.read.call(this,mem,s,response);
    if(!this.correct || !response || this.condition==="lead") return raw;
    // Both internal ticks contribute to a single increment. No synthetic
    // encoder update or command receipt on the intermediate tick.
    const h=(response[2]-(this.effect.tick-j))/2;
    if(h<1 || h>8) return raw;
    const units=2*degrees*stride;
    return raw.map((u,i)=>{
      const a=this.axes[i], k=this.condition==="crossed" ? [0,2,1,3,4][i] : i;
      const {gain,pending}=a.influence(h,this.axes[k].weights);
      const demand=2*degrees*response[1][i]-(this.condition==="omit"?0:pending);
      // Minimize velocity error plus squared deviation from the table
      // proposal and previous issued increment. No simulated alternatives.
      const v=(gain*demand+.09*u*units+.04*a.inputs[0])/(gain*gain+.09+.04);
      return clamp(v,-8*step,8*step)/units;
    });
  }
}

function create(role,swap) {
  check(["base","full","lead","online","frozen","crossed","omit"].includes(role),"Unknown role");
  const effect=new Preview(role);
  const actor=["base","full"].includes(role)?new ForecastRecovery(effect):new Credit(effect,role);
  return episode("clock",effect,undefined,actor,swap);
}
module.exports={create,Motion,Credit};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.name,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
