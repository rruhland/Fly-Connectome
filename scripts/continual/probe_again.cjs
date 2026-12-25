"use strict";
// Keep the same actuator and last command across repeated calibrations.
const {createInterface}=require("node:readline");
const {session}=require("./session_play.cjs");
const {profile}=require("./return_profile.cjs");
let send,last;
createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.pause) {
    if(role.again) {
      role.commands=profile("ramp",last,[0,0,0,0,0]).concat(role.commands);
    } else send=session(role);
  }
  const out=send(role,sample);
  if(out.issued) last=out.issued;
  process.stdout.write(JSON.stringify(out)+"\n");
});
