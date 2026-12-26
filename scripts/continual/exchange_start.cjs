"use strict";
// CL1338. Verify a compressed branch against a fully continuous arm cycle.
require("./cycle_actuator.cjs").install();
const {plant}=require("./recall_plant.cjs");
const {check}=require("./action_identity.cjs");
const {gzipSync}=require("node:zlib");
function branch({alternate,sign,rows}){
  const create=switching=>plant(issued=>({issued}),sign,switching?!alternate:alternate),actual=create();
  return rows.map(({before,origin,commands,edits},j)=>{
    const changed=j>=3&&j<6;
    const tape=before.concat(commands).map(u=>actual(u));
    const base=tape.slice(before.length);
    const variants=edits.map(({cut,options})=>options.map(sequence=>{
      const motor=create(changed);
      for(let j=0;j<16;j++)motor(origin);
      for(let j=0;j<cut;j++){
        const rec=motor(commands[j]);
        check(rec.measured.every((v,i)=>Math.abs(v-base[j].measured[i])<1e-10),"Measurement changed");
      }
      return sequence.map((u,j)=>{
        const out=motor(u);
        if(j===0)check(out.measured.every((v,i)=>Math.abs(v-base[cut].measured[i])<1e-10),"Changed cut");
        return out.steps;
      });
    }));
    const quiet=create(changed);
    for(let j=0;j<16;j++)quiet(origin);
    for(let j=0;j<commands.length;j++){
      const t=quiet(commands[j]);
      check(t.steps.every((p,k)=>p.every((x,l)=>Math.abs(x-base[j].steps[k][l])<1e-11)),"Inexact mechanics");
    }
    return {variants,tape:tape.map(({steps,measured})=>({steps,measured}))};
  });
}
if(require.main===module){
  const input=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
  process.stdout.write(gzipSync(JSON.stringify(branch(input)),{level:1}));
}
