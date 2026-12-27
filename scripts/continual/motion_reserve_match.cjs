"use strict";
// CL1817. Replay public numeric command histories in the archived simulation plant.
const fs=require("node:fs");
const assert=require("node:assert/strict");
const {curves,sign,swap,prefix,check,tapes}=JSON.parse(fs.readFileSync(0,"utf8"));
require("./plant_switch.cjs").install(curves);
const {plant}=require("./recall_plant.cjs");
const {quantize}=require("./execution_memory.cjs");
function actor(){
  return plant(issued=>({issued}),sign,swap);
}
const actual=actor();
const own=prefix.map(u=>actual(u).measured.slice(1,4));
assert.deepEqual(own.slice(-check.length),check);
function replay(mode,us){
  const tick=actor();
  const ref=[0,0,0,0,0];
  if(mode==="ready"){
    for(const u of prefix.slice(0,-26))tick(u);
    for(let k=0;k<16;k++)tick(prefix.at(-26+k));
    ref.splice(0,5,...prefix.at(-11));
  }
  const q=us.map(row=>{
    const v=ref.map((x,j)=>j>0&&j<4?x+(mode==="counts"?quantize(row[j-1]):row[j-1]):x);
    return tick(v).measured.slice(1,4).map(quantize);
  });
  return q.map(v=>v.map((x,j)=>x-q[0][j]));
}
const result={};
for(const k of ["rest","counts","ready"])result[k]=tapes.map(u=>replay(k,u));
process.stdout.write(JSON.stringify(result));
