"use strict";
// CL1090, evaluator only. Batch the original actuator over identical resting
// prefixes. Score branches here, then replay witnesses in the original world.
const {plant}=require("./recall_plant.cjs");
const {limitWrite,step}=require("./execution_memory.cjs");
const {check,dot,add,minus,scale}=require("./action_identity.cjs");

function targets(origin,deltas){
  let u=origin;
  return deltas.map(delta=>{
    const rel=minus(u,origin);
    const change=Array.isArray(delta)?delta:[delta,delta,delta];
    const goal=rel.map((x,i)=>i>=1 && i<=3?x+change[i-1]*step:x);
    u=limitWrite(add(origin,limitWrite(goal,rel)),u);
    check(u.every((v,i)=>Math.abs(v-origin[i])<=34*step),"Local limit exceeded");
    return u;
  });
}
function simulate(r,tape){
  const modes=r.modes.map(v=>v.slice()),hits=r.hits.map(h=>({...h}));
  const c=Math.cos(r.angle),s=Math.sin(r.angle);
  let p=r.ball,v=r.velocity,z=r.z,n0=r.normal,before=r.face,last=r.at/30;
  outer:for(let j=0;j<tape.length;j++){
    for(const [f,gravity,x,y,b,a,d,e] of tape[j]){
      const t=(r.at+j+f)/30,dt=t-last;
      const speed=(b-z)/dt;
      z=b;last=t;
      let flex=0;
      for(const m of modes){
        const [w,l,g,u,vel]=m,decay=Math.exp(-l*dt);
        const C=decay*Math.cos(w*dt),S=decay*Math.sin(w*dt)/w;
        m[3]=(C+l*S)*u+S*(vel-speed);
        m[4]=speed+(C-l*S)*(vel-speed)-S*(w*w+l*l)*u;
        flex+=g*m[3];
      }
      // Tilt about the normalized across vector cross([0,1,0], n).
      const h=Math.hypot(a,e);
      const n=[c*a-s*d*a/h,c*d+s*(a*a+e*e)/h,c*e-s*d*e/h];
      const face=add([x,y,b],n,flex);
      const gap0=dot(minus(p,before),n0)-.026;
      if(gravity)v=[v[0],v[1],v[2]-9.81/600];
      p=add(p,v,dt);
      const delta=minus(p,face),gap=dot(delta,n)-.026;
      const hit=hits.at(-1);
      if(hit)hit.rise=Math.max(hit.rise,p[2]-hit.z);
      if(gap0>=0 && gap<0){
        const radius=Math.hypot(...add(delta,n,-dot(delta,n)));
        if(radius>.076)break outer;
        const speed=(dot(minus(face,before),n)-dot(delta,minus(n,n0)))/dt;
        const approach=dot(v,n)-speed;
        if(approach<0){
          p=add(p,n,1.e-8-gap);
          v=add(v,n,-(1+r.level)*approach);
          if(hit && t-hit.time<.045)break outer;
          hits.push({time:t,speed,radius,z:p[2],rise:0});
          if(hits.length>=5)break outer;
        }
      }
      if(p[2]<-.08)break outer;
      before=face;n0=n;
    }
  }
  return hits.map(h=>[h.speed,h.rise,h.radius,h.time]);
}
function run({rows,patterns,sign,alternate,commands}){
  const create=()=>plant(issued=>({issued}),sign,alternate);
  const results=rows.map(()=>[]);
  const groups=new Map();
  rows.forEach((r,i)=>{
    const key=JSON.stringify(r.origin);
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(i);
  });
  for(const ids of groups.values()){
    const {origin}=rows[ids[0]];
    for(const pattern of patterns){
      const tick=create();
      for(let j=0;j<16;j++)tick(origin);
      const tape=targets(origin,pattern).map(u=>tick(u).steps);
      for(const i of ids)results[i].push(simulate(rows[i],tape));
    }
  }
  // Each returned verification tape starts with the unabridged session.
  const active=h=>h && h[0]>.05 && h[1]>=.045;
  const verified=rows.map((r,i)=>{
    const out={};
    const indices=new Set([0,Math.floor(patterns.length/2),patterns.length-1]);
    for(const n of [2,3,4]){
      const j=results[i].findIndex(v=>v.length>=n && v.slice(1,n).every(active));
      if(j>=0)indices.add(j);
    }
    const touch=results[i].findIndex(v=>v.length>=4 && v.slice(1,3).every(active));
    if(touch>=0)indices.add(touch);
    for(const j of indices){
      const tick=create();
      for(let k=0;k<r.cut;k++)tick(commands[k]);
      out[j]=targets(r.origin,patterns[j]).map(u=>tick(u).steps);
    }
    return out;
  });
  return {results,verified};
}
module.exports={targets,simulate,run};
if(require.main===module)process.stdout.write(JSON.stringify(run(JSON.parse(require("fs").readFileSync(0,"utf8")))));
