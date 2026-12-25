"use strict";
// CL1039. Use the learned displacement filter in the existing joint readout.
const common=require("./common_lift.cjs");
const {arr,check}=require("./action_identity.cjs");
const original=common.coupled;
let learned=null;
common.coupled=(surface,filters,...args)=>{
  if(!learned) return original(surface,filters,...args);
  const response=Object.create(surface);
  response.changes=j=>arr(learned.length,i=>surface.at(j-i)-surface.at(j-i-1));
  return original(response,[learned],...args);
};
const wrist=require("./wrist_return.cjs");
wrist.Across=class extends wrist.Across {
  observe(packet,q) {
    if(!this.q.length) {
      learned=packet.response;
      check(learned===null || (learned.length===30 && learned.every(Number.isFinite)),"Missing response");
      return super.observe({...packet,delay:.050},q);
    }
    return super.observe(packet,q);
  }
};
const {session}=require("./session_play.cjs");
let send;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.commands?.length) send=session(role);
  process.stdout.write(JSON.stringify(send(role,sample))+"\n");
});
