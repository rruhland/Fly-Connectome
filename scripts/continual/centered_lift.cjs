"use strict";
// CL1041. Recenter the speed forecasts without reducing their spread.
const common=require("./common_lift.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {arr,check}=require("./action_identity.cjs");
const original=common.coupled;
let learned=null;
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  const args=[surface,filters,w,history,angle,h,pitch];
  if(!learned) return original(...args,speed);
  const response=Object.create(surface);
  response.changes=j=>arr(learned.length,i=>surface.at(j-i)-surface.at(j-i-1));
  const predicted=pending(response,derivative(learned),w,history,h);
  const average=filters.reduce((s,f)=>s+pending(surface,derivative(f),w,history,h),0)/filters.length;
  const shift=predicted-average;
  const out=original(...args,speed-shift);
  return {...out,shift,pending:out.pending.map((v,i)=>i?v+shift:v)};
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
