"use strict";
// CL1072. Keep one pitch observer through the entire two-camera session.
const {check}=require("./action_identity.cjs");
const wrist=require("./wrist_return.cjs");
wrist.Across=class extends wrist.Across {
  observe(packet,q){
    if(this.q.length)return super.observe(packet,q);
    check(packet.wristAge>=.02 && packet.wristAge<=.08,"Missing wrist time");
    return super.observe({...packet,delay:packet.wristAge},q);
  }
};
const {Observer}=require("./position_response.cjs");
const {reference}=require("./learned_ready.cjs");
const body=require("./body_diversity.cjs");
const original=body.model;
let mode,bank,origin,send,update;
body.model=(initial,frozen)=>{
  if(mode==="original")return original(initial,frozen);
  check(bank && !frozen,"Missing response history");
  return {
    observe:q=>bank.observe(q,update),
    read:j=>bank.read(j),
    accept:u=>bank.accept(u.map((v,j)=>v+origin[j]))
  };
};
const {session}=require("./session_play.cjs");
function prior(rows){
  if(mode==="original")return;
  for(const t of rows){
    bank.observe(t.encoder.slice(1,4),update);
    bank.accept(t.issued.slice(1,4));
  }
}
function step(role,sample){
  if(role?.commands?.length){
    mode=role.memory;
    check(["carry","original","startup","generic"].includes(mode),"Unexpected memory");
    bank=new Observer(role.response,false);
    update=true;
    send=session(role);
  }
  if(role && !role.pause)origin=reference(role.estimate).slice(1,4);
  const out=send(role,sample);
  if(role?.pause){
    prior(out.warm);prior(out.idle);
  }else if(role){
    check(out.origin.slice(1,4).every((v,j)=>v===origin[j]),"Invalid issued origin");
    prior(out.prep);
    if(mode==="startup")update=false;
  }
  return out;
}
module.exports={step};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(step(role,sample))+"\n");
});
