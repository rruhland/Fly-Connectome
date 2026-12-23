"use strict";

// CL701. Closed-loop diagnostic in synthetic coordinates, no device interface.
const {
  practice,prior,ridge,mean,scale,dot,arr,check,stride,body,drive,proposal,
  observe,state,goal,encoder,add,minus,norm,clamp
}=require("./action_identity.cjs");
const {limitWrite}=require("./execution_memory.cjs");
const {Plant,random}=require("./lag_probe.cjs");

const zeros=n=>Array(n).fill(0);
const degrees=180/Math.PI;
const ready=encoder([.01689,-.49254,-.48437,.9769,-.73672]);
const unit=a=>scale(a,1/norm(a));
const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x];
const pose=q=>body(q,0,true);
const origin=pose(ready).slice(0,3);
const up=[0,0,1];
const maxAbs=x=>Math.max(...x.map(Math.abs));
const dt=1/30;

function camera(center,direction,vertical,focal) {
  const z=unit(direction),x=unit(cross(z,vertical)),y=cross(x,z);
  return {center,x,y,z,focal};
}
const external=camera(add(origin,[.45,-.42,.38]),[-.45,.42,-.26],up,485);

function wrist(q) {
  // Camera fixed above and behind the blade in a gripper frame. The
  // forearm direction follows pan and the summed pitch of the distal link.
  const p=pose(q),n=p.slice(3),angle=-q[1]-q[2]-q[3];
  const fore=[Math.sin(q[0])*Math.cos(angle),Math.cos(q[0])*Math.cos(angle),Math.sin(angle)];
  const center=add(add(p.slice(0,3),fore,-.165),n,.043);
  return camera(center,add(fore,n,.48),n,255);
}

// Only the environment has access to true ball position. The detector
// supplies rounded center pixels, with no diameter, depth or contact flag.
function capture(cam,point,noise) {
  const v=minus(point,cam.center),d=dot(v,cam.z);
  if (d<.04) return null;
  const uv=[cam.x,cam.y].map((axis,j)=>Math.round(dot(v,axis)*cam.focal/d+noise[j]));
  return Math.abs(uv[0])<320 && Math.abs(uv[1])<240?uv:null;
}

function ray(cam,uv) {
  return unit(add(add(cam.z,cam.x,uv[0]/cam.focal),cam.y,uv[1]/cam.focal));
}
function localize({outside,hand,enc,registered}) {
  if (!outside || !hand) return null;
  const a=registered?.[0]??external,b=registered?.[1]??wrist(enc);
  const u=ray(a,outside),v=ray(b,hand);
  const w=minus(b.center,a.center),c=dot(u,v),den=1-c*c;
  if (den<.02) return null;
  const t=(dot(w,u)-c*dot(w,v))/den,s=c*t-dot(w,v);
  if (Math.min(t,s)<=0) return null;
  const p=add(a.center,u,t),q=add(b.center,v,s);
  return norm(minus(p,q))<.012?scale(add(p,q),.5):null;
}

function arm(gain,family,swap) {
  const plant=new Plant(gain,family,swap);
  let angles=zeros(5);
  const motor=issued=>{
    plant.advance(issued.slice(1,4));
    angles=[angles[0]+.65*(issued[0]-angles[0]),...plant.q,
      angles[4]+.65*(issued[4]-angles[4])];
    return add(ready,angles,1/degrees);
  };
  motor.plant=plant;
  return motor;
}

function offer(seed) {
  const draw=random(seed);
  const offset=[(draw()-.5)*.042,(draw()-.5)*.046,.026+.155+.11*draw()];
  const velocity=[(draw()-.5)*.074,(draw()-.5)*.074,0];
  const elasticity=.73+draw()*.16;
  return {offset,velocity,elasticity};
}

// Moving disk with a finite 76 mm radius. The contact plane for a 20 mm
// ball center includes the 6 mm face half-thickness. Advance at 600 Hz,
// linearly interpolating the pose across each measured-response interval.
function relative(p,face) {
  const n=face.slice(3),r=minus(p,face.slice(0,3));
  const depth=dot(r,n);
  return {n,r,gap:depth-.026,radius:norm(add(r,n,-depth))};
}
function advance(world,q0,q1,t,path=null) {
  const a=pose(q0),b=pose(q1);
  let previous=a,elapsed=0;
  for (let j=1;j<=(path?path.length:20) && !world.end;j++) {
    const fraction=path?path[j-1].fraction:j/20;
    const h=path?(fraction-elapsed)*dt:dt/20;
    const face=path?path[j-1].pose:add(a,minus(b,a),fraction);
    face.splice(3,3,...unit(face.slice(3)));
    const before=relative(world.p,previous);
    if (!path || path[j-1].gravity) world.v[2]-=9.81*(dt/20);
    world.p=add(world.p,world.v,h);
    const near=relative(world.p,face),contacts=world.contacts,last=contacts.at(-1);
    if (last) last.height=Math.max(last.height,world.p[2]-last.z);
    if (before.gap>=0 && near.gap<0) {
      if (near.radius>.076) {
        world.end="off";
        break;
      }
      const dc=scale(minus(face.slice(0,3),previous.slice(0,3)),1/h);
      const dn=scale(minus(near.n,before.n),1/h);
      const speed=dot(dc,near.n)-dot(near.r,dn);
      const inward=dot(world.v,near.n)-speed;
      world.p=add(world.p,near.n,-near.gap+1e-8);
      if (inward<0) {
        world.v=add(world.v,near.n,-(1+world.elasticity)*inward);
        contacts.push({ms:1000*(t+fraction)*dt,radius:near.radius,speed,z:world.p[2],
          outgoing:world.v.slice(),height:0});
        if (world.logNormals) world.logNormals.push(near.n.slice());
        if (last && contacts.at(-1).ms-last.ms<45) world.end="settled";
      }
    }
    if (world.p[2]<origin[2]-.08) world.end="below";
    previous=face;
    elapsed=fraction;
  }
}

// Independent execution evidence. Only observed exchanges qualify. For
// speed assemble the projected query features using the CL694 full layout.
// Every addition is at a 2*k horizon, never a synthetic interleaved read.
function updateIssued(mem,recent,q,ref,role) {
  const prev=recent.at(-1);
  const now={r:ref,d:scale(minus(q,ref),1/stride),q,
    v:prev?scale(minus(q,prev.q),1/(2*stride)):zeros(5),
    last:zeros(5),older:prev?prev.u:zeros(5)};
  for (let k=1;k<=Math.min(22,recent.length);k++) {
    const past=recent.at(-k),h=2*k,g=mem[h-1];
    for (let j=0;j<5;j++) {
      const x=[(ref[j]-past.r[j])/(h*stride),now.d[j],now.v[j],0,
        past.d[j],past.v[j],0,past.older[j]];
      const y=role==="exposure"?0:past.u[(j+(role==="rotated"?4:0))%5];
      for (let a=0;a<8;a++) if (x[a]!==0) {
        for (let b=0;b<8;b++) g[9*a+b]+=x[a]*x[b];
        g[9*a+8]+=x[a]*y;
      }
    }
  }
  recent.push(now);
  return now;
}

function controller(table,optics,role,adapter=null) {
  const mem=role==="cold"?ridge().map(g=>scale(g,1/560)):table.map(g=>g.slice());
  const action=drive(ready,{q:ready,visible:[0]},optics,adapter?.correction);
  const recent=[],issuedHistory=[];
  let previous=null,lastSeen=-Infinity,ref=ready,old=zeros(5),active=false,stopped=false;
  let lastQ=ready;
  // Two registered views at one nominal frame of latency. No clock of
  // release, contact or terminal conditions is passed to this function.
  return (tick,sample,q)=>{
    const pos=sample?localize(sample):null;
    const allowed=adapter?adapter.allowed(pos,sample):true;
    let packet=null;
    if (pos) {
      if (previous && lastSeen===tick-1) {
        const v=scale(minus(pos,previous),30);
        packet=[...pos,...v,0];
        if (allowed && v[2]<-.28 && pos[2]>origin[2]+.045) active=true;
      }
      previous=pos;
      lastSeen=tick;
    }
    if (active && tick-lastSeen>3) stopped=true;
    if (!active && adapter) adapter.wait(2*tick,packet);
    if (!active || stopped || role==="hold") return {issued:old,active,stopped};
    if (adapter) adapter.before(action,q);
    const start=add(ready,old,1/degrees);
    let evidence;
    if (role!=="frozen" && role!=="internal")
      evidence=updateIssued(mem,issuedHistory,q,start,role);
    for (let j=recent.length?2*tick-1:2*tick;j<=2*tick;j++) {
      const s=state(recent.at(-1),j%2?lastQ:q,ref);
      if (role==="internal") observe(mem,recent,s);
      const response=action(j,j%2?null:packet);
      s.u=adapter?adapter.read(mem,s,response):proposal(mem,s,response);
      ref=goal(ref,s.u);
      recent.push(s);
    }
    lastQ=q;
    const next=limitWrite(scale(minus(ref,ready),degrees),old);
    if (evidence) evidence.u=scale(minus(next,old),1/(stride*degrees));
    if (adapter) adapter.receipt(next);
    old=next;
    return {issued:old,active,stopped};
  };
}

const wait=15,duration=75;
function episode(table,optics,gain,family,swap,seed,role,kind="drop",options=null) {
  const caseData=offer(seed),start=add(origin,caseData.offset);
  const world={p:start,v:caseData.velocity,elasticity:caseData.elasticity,contacts:[]};
  if (options?.logNormals) world.logNormals=options.logNormals;
  const motor=arm(gain,family,swap),policy=controller(table,optics,role,options?.adapter),draw=random(seed+4411);
  let q=ready,delayed=null,lastQ=ready,seen=0,trigger=null,write=null,motion=null,expired=null;
  const outputs=[];
  for (let i=-wait;i<duration;i++) {
    const tick=i+wait,current=encoder(q);
    if (options?.carry && kind!=="drop" && i>=0) world.p=options.carry(start,caseData,i);
    else if (kind!=="drop" && i>=0) {
      const speed=({hold:0,lower:.09,carry:.65})[kind];
      world.p=add(start,up,-Math.min(caseData.offset[2]-.07,speed*i*dt));
    }
    const nextView=world.end ? null : {
      outside:capture(external,world.p,[draw()-.5,draw()-.5]),
      hand:capture(wrist(q),world.p,[draw()-.5,draw()-.5]),enc:current
    };
    if (options?.mark && nextView) options.mark(nextView,q,i,start,world.p);
    if (delayed && localize(delayed)) seen++;
    const {active,issued,stopped}=policy(tick,delayed,current);
    delayed=nextView;
    if (active && trigger==null) trigger=i;
    if (stopped && expired==null) expired=i;
    if (maxAbs(issued)>1e-10 && write==null) write=i;
    outputs.push(issued);
    const after=motor(issued);
    if (motion==null && maxAbs(minus(encoder(after),ready))*degrees>=.17) motion=i+1;
    if (kind==="drop" && i>=0 && !world.end) advance(world,q,after,i,options?.path?.(motor.plant,q,after));
    lastQ=q;
    q=after;
  }
  const contacts=world.contacts;
  const good=contacts.map(c=>c.speed>.010 && c.height>=.045);
  const active=good.filter(Boolean).length;
  let count=0;
  while (good[count]) count++;
  const last=encoder(q),rest=maxAbs(minus(last,ready))*degrees;
  const settled=rest<.35 && maxAbs(minus(last,encoder(lastQ)))*degrees<.09;
  return {outputs,details:{seed,trigger,write,motion,expired,seen,end:world.end??"cap",
    contacts,active,count,settled,rest,passive:contacts.filter(c=>c.speed<=.01).length}};
}

const roles=["execution","internal","frozen","rotated","exposure","cold","hold"];
const bodies=["curve","limited"].flatMap(f=>[false,true].map(s=>[f,s]));
const avgOrNull=xs=>xs.length?mean(xs):null;
const summarize=rows=>{
  const all=rows.flatMap(r=>r.contacts);
  const first=rows.flatMap(r=>r.contacts.slice(0,1));
  const count=fn=>rows.filter(fn).length;
  const time=k=>avgOrNull(rows.flatMap(r=>r[k]==null?[]:[r[k]*1000*dt]));
  return {offers:rows.length,triggered:count(r=>r.trigger!=null),wrote:count(r=>r.write!=null),
    missed:count(r=>!r.contacts.length),early:count(r=>r.write!=null && r.write<0),
    triggerMs:time("trigger"),writeMs:time("write"),motionMs:time("motion"),
    contactMs:avgOrNull(first.map(c=>c.ms)),firstSpeed:avgOrNull(first.map(c=>c.speed)),
    first:count(r=>r.count>=1),two:count(r=>r.count>=2),three:count(r=>r.count>=3),
    peak:Math.max(...rows.map(r=>r.count)),active:rows.reduce((s,r)=>s+r.active,0),
    passive:rows.reduce((s,r)=>s+r.passive,0),off:count(r=>r.end==="off"),
    errorCm:avgOrNull(all.map(c=>100*Math.abs(c.height-.16))),settled:count(r=>r.settled)};
};

function selfCheck() {
  for (const q of [ready,add(ready,[.01,.02,-.01,.04,-.025])]) {
    const point=add(origin,[.01,0,.16]);
    const a=capture(external,point,[0,0]),b=capture(wrist(q),point,[0,0]);
    const p=localize({outside:a,hand:b,enc:encoder(q)});
    check(p && norm(minus(p,point))<.005,"Camera round trip");
    check(!localize({outside:a,hand:null,enc:q}),"One-view leak");
  }
  const normal=pose(ready).slice(3);
  function falling(offset) {
    const p=add(add(origin,normal,.03),[offset,0,0]);
    const w={p,v:[0,0,-1],contacts:[],elasticity:.8};
    advance(w,ready,ready,0);
    return w;
  }
  const passive=falling(0);
  check(passive.contacts.length===1 && passive.contacts[0].speed===0
    && Math.abs(passive.contacts[0].outgoing[2]-.84)<.03,"Passive impact");
  check(falling(.11).end==="off","Finite radius");
  const mem=arr(45,()=>zeros(72)),history=[];
  const a=updateIssued(mem,history,ready,ready,"execution");
  a.u=[0,.1,0,0,0];
  updateIssued(mem,history,ready,add(ready,a.u,stride),"execution");
  check(mem[0].every(x=>!x) && mem[1][8]>0,"Horizon alignment");
}

function analyze(table,optics,gain) {
  selfCheck();
  const trials=[],waiting=[];
  for (const [family,swap] of bodies) {
    for (const kind of ["hold","lower","carry"]) {
      const {details}=episode(table,optics,gain,family,swap,70101,"execution",kind);
      waiting.push({family,swap,kind,trigger:details.trigger,write:details.write,motion:details.motion});
    }
    for (let seed=70101;seed<=70106;seed++) {
      const data={},divergence={};
      let reference;
      for (const role of roles) {
        const {outputs,details}=episode(table,optics,gain,family,swap,seed,role);
        data[role]=details;
        if (role==="execution") reference=outputs;
        else {
          const j=outputs.findIndex((v,i)=>maxAbs(minus(v,reference[i]))>1e-9);
          divergence[role]=j<0?null:j-wait;
          if (j<0) check(JSON.stringify(details)===JSON.stringify(data.execution),"Unexplained change");
        }
      }
      trials.push({family,swap,seed,divergence,data});
    }
  }
  const report=items=>Object.fromEntries(roles.map(k=>[k,summarize(items.map(a=>a.data[k]))]));
  const scores=report(trials),separate=["curve","limited"].map(f=>report(trials.filter(t=>t.family===f)));
  const pairs={};
  for (const role of roles.slice(1)) {
    const changed=trials.filter(t=>t.divergence[role]!=null);
    const gains=trials.map(({data:d})=>Number(d.execution.count>=2)-Number(d[role].count>=2));
    const before=trials.filter(({data,divergence})=>divergence[role]!=null &&
      divergence[role]*1000*dt<Math.min(data.execution.contacts[0]?.ms??Infinity,
        data[role].contacts[0]?.ms??Infinity)).length;
    pairs[role]={different:changed.length,before,wins:gains.filter(x=>x>0).length,
      displaced:gains.filter(x=>x<0).length,withoutBest:gains.reduce((a,b)=>a+b,0)-Math.max(...gains)};
  }
  const gates={
    noFalseWrites:waiting.every(r=>r.write==null) && !scores.execution.early,
    pairs:["internal","frozen"].every(k=>scores.execution.two-scores[k].two>=3
      && separate.every(s=>s.execution.two>s[k].two) && pairs[k].withoutBest>0),
    broken:["exposure","rotated"].every(k=>scores.execution.two>scores[k].two),
    preserved:["internal","frozen"].every(k=>scores.execution.three>=scores[k].three
      && scores.execution.settled>=scores[k].settled)
  };
  return {scores,pairs,gates,byFamily:{curve:separate[0],limited:separate[1]},waiting,trials};
}

function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

module.exports={episode,ready,dt,degrees,external,wrist,capture,localize,offer,summarize,bodies,arm,advance,pose};
if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
