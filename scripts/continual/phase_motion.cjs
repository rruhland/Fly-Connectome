"use strict";
// CL810. Offline mechanical stress. Change where movement falls within a
// pair of reads while preserving the final displacement at equal commands.
const {Plant}=require("./lag_probe.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const {environment}=require("./recorded_motion.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {add,minus,scale,check}=require("./action_identity.cjs");
const {degrees}=require("./delayed_contacts.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;
const zero=()=>[0,0,0];

class Phase {
  constructor(pattern,swap) {
    check([-1,0,1].includes(pattern),"Invalid phase");
    this.sign=[-pattern,pattern,-pattern];
    this.motor=new Plant(gain,"curve",swap);
    this.changed=false;
    this.offset=zero();
    this.trigger=false;
  }
  advance(pitch) {
    const p=this.motor;
    const moving=pitch.some((u,i)=>u!==p.last[i]);
    this.trigger=this.changed && !moving;
    this.changed=moving;
    this.prev=this.offset;
    this.from=p.q;
    p.advance(pitch);
    if(this.trigger) {
      this.mid=p.response.map((_,a)=>{
        const row=p.response[p.permutation[a]];
        let x=0;
        for(let k=1;k<p.steps.length;k++) x+=p.steps[k][a]*row[Math.min(k,row.length)-1];
        return x;
      });
    }
    this.offset=this.at(1);
  }
  at(f) {
    if(!this.trigger) return scale(this.prev,1-f*f*(3-2*f));
    // Nominal displacement so far, piecewise linear as in CL703.
    return this.from.map((v,i)=>{
      const x=f<=.96?(this.mid[i]-v)*f/.96:
        this.mid[i]-v+(this.motor.q[i]-this.mid[i])*(f-.96)/.04;
      return this.sign[i]*clamp(x,-2*step,2*step);
    });
  }
}

function wrap(play,sign,swap,pattern) {
  const residual=new Recurring(sign);
  const phase=new Phase(pattern,swap);
  let now=-1,request;
  const mixed={
    get onset() {return residual.onset;},
    observe(j,angle) {
      residual.observe(j,angle);
      now=j;
      phase.advance(request.slice(1,4));
    },
    at(t) {
      const raw=residual.at(t);
      if(now<0 || !pattern) return raw;
      const extra=phase.at(clamp(t-now,0,1));
      return add(raw,[0,...scale(extra,1/degrees),0]);
    }
  };
  const act=environment((obs,q)=>{
    const result=play(obs,q);
    request=result.issued;
    return result;
  },sign,swap,mixed);
  return obs=>({...act(obs),events:residual.events.length});
}
module.exports={Phase,wrap};
