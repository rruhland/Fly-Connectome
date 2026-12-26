"use strict";
// CL1540. Retrieve once, after the first public read and before permission.
const actor=require("./stopping_play.cjs");
const {step}=require("./execution_memory.cjs");

function select(issued,encoder,{entries,pooled,frozen,mode}){
  const cmd=issued.slice(1,4);
  const key=cmd.concat(cmd.map((x,i)=>x-encoder[i])).map(x=>x/step);
  if(key.length!==6||!key.every(Number.isFinite)||!entries.length)throw Error("Missing Ready read");
  const d=entries.map(e=>e.key.reduce((s,x,i)=>s+(x-key[i])**2,0));
  const nearest=d.indexOf(Math.min(...d));
  const body={nearest:entries[nearest].body,pooled,frozen}[mode];
  if(body?.length!==3||!body.every(Number.isFinite))throw Error("Invalid response");
  return {key,d,nearest,body};
}
let memory,body,pending;
function run(role,sample){
  if(role&&!role.pause){
    memory=role.memory;
    body=role.local.response;
    pending=true;
  }
  const out=actor.run(role,sample);
  if(!sample||!pending)return out;
  if(out.started||out.choice)throw Error("No inactive read");
  pending=false;
  const lookup=select(out.issued,out.encoder,memory);
  body.splice(0,3,...lookup.body);
  return {...out,lookup};
}
module.exports={select,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
