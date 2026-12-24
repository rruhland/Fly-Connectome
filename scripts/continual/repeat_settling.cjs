"use strict";
// CL753. Stress only. Keep every disturbance continuous and non-overlapping.
const {createInterface}=require("node:readline");
const {Residual,wave,environment}=require("./recorded_motion.cjs");
const {policy}=require("./shaft_control.cjs");
const {step}=require("./execution_memory.cjs");

class Recurring {
  constructor(sign) {
    this.sign=sign;
    this.current=new Residual(sign);
    this.onset=null;
    this.events=[];
    this.direction=0;
    this.last=this.travel=0;
  }
  observe(j,angle) {
    const delta=angle-this.last;
    if(delta*this.travel<=0) {
      const t=j+.21;
      if(Math.abs(this.travel)>=4*step &&
         (this.onset===null || (t-this.current.onset)*1000/30>=wave.at(-1).t)) {
        this.direction ||= Math.sign(this.travel);
        const sign=this.sign*this.direction*Math.sign(this.travel);
        this.current=new Residual(sign);
        this.current.onset=t;
        this.onset ??= t;
        this.events.push({t,sign});
      }
      this.travel=0;
    }
    this.travel+=delta;
    this.last=angle;
  }
  at(t) {return this.current.at(t);}
}

function create(role,sign,swap) {
  const response=new Recurring(sign);
  const act=environment(policy(role),sign,swap,response);
  return obs=>({...act(obs),events:response.events.length});
}
module.exports={Recurring,create};
if(require.main===module) {
  let act;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) act=create(role.role,role.sign,role.swap);
    process.stdout.write(JSON.stringify(act(sample))+"\n");
  });
}
