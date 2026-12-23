"use strict";
// CL718. Public camera packets, encoder feedback and command receipts only.
const {readFileSync}=require("node:fs");
const {gunzipSync}=require("node:zlib");
const {createInterface}=require("node:readline");
const {prior,practice,check,body,ridge,arr,dot,norm,add,scale,minus,mean,goal,state,encoder}=require("./action_identity.cjs");
const {ready,degrees,arm,pose}=require("./delayed_contacts.cjs");
const {path}=require("./causal_impact.cjs");
const {limitWrite}=require("./execution_memory.cjs");
const {Recover}=require("./recovery.cjs");

function read(file) {
  const data=readFileSync("artifacts/"+file);
  return JSON.parse((file.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
}
const donor=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
check(donor.n===74770 && donor.strokes===22,"Donor changed");
const optics=read("cl666_motion_frame/results.json").symmetric;
const home=pose(ready).slice(0,3);

// Centered least squares at the delivered sample times. Acceleration is
// transferred from the table. Nominal camera age is one frame in either arm.
function forecast(window, minimum=3) {
  if(window.length<Math.max(2,minimum)) return null;
  const time=window.map(p=>p.t), T=time.map(t=>t-mean(time));
  const cols=arr(3,k=>window.map(p=>[0,p.y,p.z][k]));
  const slope=cols.map(v=>dot(v,T)/dot(T,T));
  const k=Math.min(norm(slope)*4,optics.length-1),i=Math.min(Math.floor(k),optics.length-2);
  const row=add(optics[i],minus(optics[i+1],optics[i]),k-i);
  const a=add(row.slice(1),slope,row[0]),half=T.map(x=>x*x/2),last=T.at(-1);
  const w=add(slope,a,-dot(T,half)/dot(T,T));
  const v=add(w,a,last),p=add(add(cols.map(mean),w,last),a,half.at(-1)-mean(half));
  const g=a[2],gap=p[2]-.026,disc=v[2]**2-2*g*gap;
  if (disc<=0) return null;
  const root=Math.sqrt(disc);
  const dt=v[2]<0?2*gap/(root-v[2]):(-root-v[2])/g;
  if(!(dt>0 && dt<14/30)) return null;
  return {time:time.at(-1)-1/30+dt, velocity:add(v,a,dt)};
}

// Same CL698 table direction and speed coefficients with zero supplied twist.
// Each delivered frame can revise the request. No scheduled joint trajectory.
function request() {
  const {pose:base,tangent:J}=body(ready),axis=base.slice(3);
  const col=(M,j)=>M.map(a=>a[j]),rot=J.slice(3);
  const s=arr(5,j=>dot(axis,col(J.slice(0,3),j)));
  const axial=scale(s,1/(dot(s,s)+.000001));
  const cross=arr(5,j=>{const z=col(rot,j);return scale(z,1/(dot(z,z)+.05));});
  const gains=arr(3,j=>Math.max(1,norm(rot.map(r=>dot(r,col(cross,j))))));
  const A=cross.map(r=>r.map((x,i)=>x/gains[i]));
  let first=null,turn,deadline,effort;
  return (tick,fit,override)=>{
    if(fit) {
      deadline=fit.time*60;
      const v=fit.velocity;
      first??=v[2];
      effort=override??(-.052296059954611056*first);
      const lateral=add(v,axis,-dot(v,axis));
      turn=A.map(r=>-.5011272646126272*dot(r,lateral)/Math.max(.25,norm(v)));
    }
    if(deadline!=null && tick<deadline+2)
      return [add(ready,turn),scale(axial,effort/60),deadline-tick];
  };
}

function policy(role,effect=null,fitWindow=forecast,
                recover=new Recover("proportional","original",-optics[0][3])) {
  if(role==="fixed") recover.phase="fixed";
  const bank=role==="cold"?ridge().map(g=>scale(g,1/560)):donor.bank;
  const action=request();
  let ref=ready,lastQ=ready,previous=null,issued=[0,0,0,0,0],tick=0;
  let started=false,stopped=false,recent=[],last=-Infinity,estimate=null;
  return ({samples,allowed},q)=>{
    const now=tick/60;
    let fit=null;
    const group=role==="regular"?samples.slice(-1):samples;
    for(const sample of group) {
      if(!sample) continue;
      check(sample.t<=now+1e-8 && sample.t>last,"Observation time");
      last=sample.t;
      const p=role==="regular"?{...sample,t:now}:sample;
      const prior=recent.at(-1);
      if(prior && (p.t-prior.t>.085 || p.vz-prior.vz>.65)) recent=[];
      recent.push(p);
      recent=recent.slice(-6);
      fit=fitWindow(recent);
    }
    const adjustment=effect?.observe(now,q,allowed?fit:null);
    started ||= allowed;
    if(started && now-last>.120) stopped=true;
    if(started && !stopped && role!=="hold") {
      recover.before(action,q);
      for(let j=previous?tick-1:tick;j<=tick;j++) {
        const s=state(previous,j%2?lastQ:q,ref);
        const response=action(j,j===tick?fit:null,adjustment);
        s.u=recover.read(bank,s,response);
        ref=goal(ref,s.u);
        previous=s;
      }
      issued=limitWrite(scale(minus(ref,ready),degrees),issued);
      recover.receipt(issued);
      lastQ=q;
      if(fit) estimate=fit.time;
    }
    tick+=2;
    return {issued,started,stopped,estimate,...(effect?{effect:effect.report()}:{}),lag:recover.advance?.slice(1,4)??null};
  };
}

// Physics wrapper. Neither simulated motion nor body settings enter policy().
function episode(role,effect=null,fitWindow=forecast,recover,swap=false) {
  const motor=arm(read("cl696_desk_response/results.json").gain,"curve",swap);
  const play=policy(role,effect,fitWindow,recover);
  let q=ready;
  return observation=>{
    const cmd=play(observation,encoder(q));
    const after=motor(cmd.issued);
    const steps=path(motor.plant,q,after).map(p=>[p.fraction,p.gravity,
      ...minus(p.pose.slice(0,3),home),...p.pose.slice(3)]);
    const measured=scale(minus(q,ready),degrees);
    q=after;
    return {...cmd,measured,steps};
  };
}
module.exports={episode,policy,forecast,request};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=episode(msg.role);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
