"use strict";
// CL1029. Timing estimates from the side camera have no authority over
// wrist exposure times. Keep the legacy wrist prior in both arms.
const wrist=require("./wrist_return.cjs");
wrist.Across=class extends wrist.Across {
  observe(packet,q) {
    return super.observe(this.q.length?packet:{...packet,delay:.050},q);
  }
};
const {session}=require("./session_play.cjs");
let send;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.commands?.length) send=session(role);
  process.stdout.write(JSON.stringify(send(role,sample))+"\n");
});
