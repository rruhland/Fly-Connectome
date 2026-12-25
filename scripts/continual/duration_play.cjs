"use strict";
// CL1043. Correct remaining time for pitch increments. Retain expiry.
const common=require("./common_lift.cjs");
const {check}=require("./action_identity.cjs");
const original=common.coupled;
let duration=null;
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  check(duration>0 && Number.isFinite(duration),"Missing duration lesson");
  const corrected=h*duration;
  return {...original(surface,filters,w,history,angle,corrected,pitch,speed),corrected};
};
const wrist=require("./wrist_return.cjs");
wrist.Across=class extends wrist.Across {
  observe(packet,q) {
    if(!this.q.length) {
      duration=packet.duration;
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
