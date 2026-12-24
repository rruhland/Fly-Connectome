"use strict";
// CL753. Measured shoulder travel and replay in the last unchanged pitch interval.
const {execFileSync}=require("node:child_process");
const {parse,mean}=require("./desk_response.cjs");
const {step,quantize}=require("./execution_memory.cjs");
const {Plant}=require("./lag_probe.cjs");
const {Residual}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const {degrees}=require("./delayed_contacts.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;

function describe(tape) {
  const last=tape.at(-1).u;
  let lo=tape.findLastIndex(r=>r.u.some((x,i)=>x!==last[i]))+1;
  const model=new Plant(gain,"curve",false);
  const alternatives={single:new Residual(1),opposite:new Residual(-1),
    repeat:new Recurring(1),inverse:new Recurring(-1)};
  const triggers=[];
  let old=0,travel=0;
  const rows=tape.map((r,j)=>{
    const u=r.u.map(quantize);
    const dx=u[0]-old;
    if(travel*dx<=0) {
      if(Math.abs(travel)>=4*step) triggers.push(j);
      travel=0;
    }
    old=u[0];travel+=dx;
    const result={ms:r.t,observed:r.q[0],nominal:quantize(model.q[0])};
    for(const [name,e] of Object.entries(alternatives)) {
      result[name]=quantize(model.q[0]+e.at(j)[1]*degrees);
      e.observe(j,u[0]);
    }
    model.advance(u);
    return result;
  });
  function movement(name) {
    if(lo===rows.length-1) return null;
    let sign=0,reversals=0,path=0,late=0;
    const errors=[];
    for(let i=lo+1;i<rows.length;i++) {
      const a=rows[i-1],b=rows[i],x=b[name]-a[name];
      path+=Math.abs(x);
      if(a.ms-rows[lo].ms>=100) late+=Math.abs(x);
      if(1000*Math.abs(x)>3*(b.ms-a.ms)) {
        if(x*sign<0) reversals++;
        sign=Math.sign(x);
      }
      errors.push(Math.abs(x-(b.observed-a.observed)));
    }
    return {path,late,reversals,increment_mae:mean(errors)};
  }
  return {id:tape[0].id,start:rows[lo].ms,stop:rows.at(-1).ms,triggers,
    applied:alternatives.repeat.events,tail:Object.fromEntries(
      ["observed","nominal",...Object.keys(alternatives)].map(k=>[k,movement(k)])),rows};
}

function holds() {
  const path="aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv";
  return parse(execFileSync("git",["show",path],{encoding:"utf8"})).filter(t=>t[0].id>=51).map(describe);
}
module.exports={holds,describe};
if(require.main===module) process.stdout.write(JSON.stringify(holds(),null,2)+"\n");
