"use strict";
// CL1036. Register wrist markings against a separate observed exposure delay.
const wrist=require("./wrist_return.cjs");
const {check}=require("./action_identity.cjs");
wrist.Across=class extends wrist.Across {
  observe(packet,q) {
    if(this.q.length) return super.observe(packet,q);
    check(packet.wristAge>=.02 && packet.wristAge<=.08,"No wrist timing");
    return super.observe({...packet,delay:packet.wristAge},q);
  }
};
const {session}=require("./session_play.cjs");
let send;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.commands?.length) send=session(role);
  process.stdout.write(JSON.stringify(send(role,sample))+"\n");
});
