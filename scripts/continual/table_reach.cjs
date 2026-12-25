"use strict";
// CL1075. Direct command from the temporal center and gain of the response.
const {Observer}=require("./position_response.cjs");
const {plant}=require("./recall_plant.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check}=require("./action_identity.cjs");
const {limitWrite,quantize,clamp}=require("./execution_memory.cjs");
const axes=[0,1,2];
const encoder=q=>axes.map(j=>quantize((q[j+1]-ready[j+1])*degrees));
const save=b=>({mean:b.w.slice(),P:b.P.map(v=>v.slice())});

function learn(rows,alternate,sign,initial,generic,verify,stop) {
  const memory=new Observer(initial,false),cold=new Observer(generic,false);
  let prepared;
  const step=plant(({u,q},pose)=>{
    const z=encoder(pose);
    if(verify)check(z.every((v,j)=>q[j]===v),"Replay mismatch");
    for(const b of [memory,cold]){
      b.observe(z);
      b.accept(u.slice(1,4));
    }
    return {issued:u};
  },sign,alternate);
  for(let i=0;i<rows.length;i++){
    if(i===stop)prepared=save(memory);
    step(rows[i]);
  }
  return {prepared,carry:save(memory),generic:save(cold)};
}

function translate(goal,t,j,w){
  const mass=w.reduce((a,v)=>a+v,0);
  const gain=clamp(mass,.5,1.5);
  const age=clamp(w.reduce((a,v,k)=>a+k*v,0)/gain,0,7);
  const at=t+age,lo=Math.floor(at),f=at-lo;
  const point=i=>goal[Math.min(i,goal.length-1)][j];
  return ((1-f)*point(lo)+f*point(lo+1))/gain;
}

function act(goal,alternate,sign,prior,key) {
  const b=new Observer(prior,false);
  const u=[],q=[];
  let prev=[0,0,0];
  const step=plant((t,pose)=>{
    const z=encoder(pose);
    b.observe(z,key!=="frozen" && key!=="fixed");
    const next=key==="plain"?goal[t]:axes.map(j=>translate(goal,t,j,b.read(j)));
    prev=limitWrite(next,prev);
    u.push(prev);
    b.accept(prev);
    return {issued:[0,...prev,0]};
  },sign,alternate);
  for(let t=0;t<=goal.length;t++)q.push(step(Math.min(t,goal.length-1)).measured.slice(1,4));
  u.pop();
  return {u,q};
}

function experiment({initial,generic,targets,sessions}) {
  return sessions.map(({rows,alternate,sign,stop})=>{
    const same=learn(rows,alternate,sign,initial,generic,true,stop);
    const other=learn(rows,!alternate,sign,initial,generic,false,stop);
    const priors={...same,other:other.carry,frozen:same.carry,table:initial,fixed:initial,plain:initial};
    return targets.map(goal=>Object.fromEntries(Object.entries(priors).map(([k,p])=>
      [k,act(goal,alternate,sign,p,k)])));
  });
}
module.exports={act,translate,experiment};
if(require.main===module){
  const data=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
  const trials=experiment(data);
  process.stdout.write(JSON.stringify({trials,files:Object.keys(require.cache),node:process.version}));
}
