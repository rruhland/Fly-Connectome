"use strict";
// CL1092. Group only by issued prefix, ignoring which continuation won.
const {targets,simulate}=require("./cycle_reach.cjs");
const {plant}=require("./recall_plant.cjs");
const {check}=require("./action_identity.cjs");
const {step}=require("./execution_memory.cjs");

function analyze({rows,patterns,alternate,sign,choices}){
  const cache=new Map();
  return rows.map(r=>{
    const groups=new Map();
    for(const j of choices[r.seed]){
      const id=JSON.stringify([r.origin,j]);
      if(!cache.has(id)){
        const tick=plant(issued=>({issued}),sign,alternate);
        for(let t=0;t<16;t++)tick(r.origin);
        const u=targets(r.origin,patterns[j]);
        cache.set(id,{u,tape:u.map(x=>tick(x).steps)});
      }
      const {u,tape}=cache.get(id);
      const h=simulate(r,tape);
      const [v,z,radius,t]=h[1];
      check(v>.05 && z>=.045,"Lost the second hit");
      const n=Math.ceil(30*t-r.at-1e-9);
      check(n>0,"Missing movement");
      const key=JSON.stringify(u.slice(0,n));
      const room=u[n-1].slice(1,4).map((x,i)=>34+(x-Math.max(0,r.origin[i+1]))/step);
      const pair=!!(h[2] && h[2][0]>.05 && h[2][1]>=.045);
      if(!groups.has(key))groups.set(key,{speed:v*1000,rise:z*1000,time:t*1000,radius:radius*1000,
        travel:room.reduce((a,b)=>a+b),wins:[],losses:[]});
      const record=groups.get(key);
      check(record.time===1000*t && record.speed===1000*v && Math.abs(record.rise-1000*z)<1e-8,
            "Collapsed different second impacts");
      record[pair?"wins":"losses"].push(j);
    }
    return {seed:r.seed,prefixes:[...groups.values()]};
  });
}
if(require.main===module)process.stdout.write(JSON.stringify(analyze(JSON.parse(require("fs").readFileSync(0,"utf8")))));
