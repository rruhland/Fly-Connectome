"use strict";
// CL1048. Normalized correction for a learned speed deficit.
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {dot}=require("./action_identity.cjs");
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
  const base=original(...args,speed);
  const average=base.pending.slice(1).reduce((a,b)=>a+b,0)/filters.length;
  const deficit=speed>0?Math.max(0,average-predicted):0;
  const tap=derivative(learned);
  let energy=.016**2;
  const gain=w.map((axis,i)=>{
    const response=arr(axis.length+tap.length-1,k=>
      .030*lever[i]*dot(tap,tap.map((_,j)=>axis[k-j]??0)));
    energy+=dot(response,response);
    return effects(response,h)[1];
  });
  const change=base.change.map((v,i)=>v+deficit*gain[i]/energy);
  return {...base,nominal:base.change,change,deficit};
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
