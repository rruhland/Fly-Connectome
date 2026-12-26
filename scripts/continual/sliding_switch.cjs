"use strict";
const short=require("./sliding_skill.cjs"),base=require("./compact_transfer.cjs");
let player;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.commands?.length)player=role.weightsShort?short:base;
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
