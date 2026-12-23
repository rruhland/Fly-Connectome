"use strict";

// CL708. Synthetic detector and a one-point passive camera correction.
const {practice,prior,arr,check,mean,add,minus,scale,dot,norm}=require("./action_identity.cjs");
const {random}=require("./lag_probe.cjs");
const {stimulus}=require("./observe_first.cjs");
const {Recover}=require("./recovery.cjs");
const {ready,pose,external,wrist,capture,offer,bodies,episode,summarize}=require("./delayed_contacts.cjs");
const {path}=require("./causal_impact.cjs");

const normalize=v=>scale(v,1/norm(v));
const cross=([a,b,c],[d,e,f])=>[b*f-c*e,c*d-a*f,a*e-b*d];
const direction=(uv,cam)=>normalize([uv[0]/cam.focal,uv[1]/cam.focal,1]);
const expected=pose(ready).slice(0,3);
function project(cam,p) {
  const v=minus(p,cam.center);
  return [cam.x,cam.y].map(a=>dot(v,a)*cam.focal/dot(v,cam.z));
}

// Minimum rotation that maps the observed anchor bearing to the nominal
// bearing. A single ray gives no twist about itself.
function align(from,to) {
  const k=cross(from,to),c=dot(from,to);
  check(c>-.99,"Antipodal bearings");
  return x=>add(add(x,cross(k,x)),cross(k,cross(k,x)),1/(1+c));
}

function corrector(mode,cam,observed) {
  const target=project(cam,expected),shift=minus(target,observed);
  const rotate=align(direction(observed,cam),direction(target,cam));
  return uv=>{
    if (!uv) return null;
    if (mode==="pixel") return add(uv,shift);
    const v=rotate(direction(uv,cam));
    if (v[2]<=0) return null;
    return scale(v.slice(0,2),cam.focal/v[2]);
  };
}

// Only pixel evidence enters this estimator. It uses six simultaneous
// static observations. There is no learning after the startup fit.
class Registration {
  constructor(mode) {
    this.mode=mode;
    this.marks=[];
    this.fit=null;
  }
  apply(sample,pair) {
    if (!this.fit && pair.every(Boolean)) {
      this.marks.push(pair);
      if (this.marks.length===6) {
        this.fit=[external,wrist(ready)].map((cam,i)=>{
          const uv=arr(2,k=>mean(this.marks.map(point=>point[i][k])));
          return corrector(this.mode,cam,uv);
        });
      }
    }
    for (const packet of [sample,sample.marker]) if (packet) {
      packet.outside=this.fit?this.fit[0](packet.outside):null;
      packet.hand=this.fit?this.fit[1](packet.hand):null;
    }
  }
}

// Everything below this line belongs to the synthetic rig and evaluation.
function rotate(v,k,a) {
  const i=(k+1)%3,j=(k+2)%3,w=v.slice();
  w[i]=Math.cos(a)*v[i]-Math.sin(a)*v[j];
  w[j]=Math.sin(a)*v[i]+Math.cos(a)*v[j];
  return w;
}
function moved(cam,settings) {
  const axes=[cam.x,cam.y,cam.z];
  const map=v=>arr(3,i=>dot(v,axes.map(a=>a[i])));
  const basis=arr(3,j=>map(settings.angles.reduce((v,a,k)=>rotate(v,k,a),
    arr(3,k=>Number(k===j)))));
  return {x:basis[0],y:basis[1],z:basis[2],focal:cam.focal,
    center:add(cam.center,map(settings.shift))};
}

function perturb(seed,condition) {
  const draw=random(seed+41400),sign=()=>draw()<.5?-1:1;
  const joint=condition==="compound";
  return ["external","wrist"].map(name=>{
    const tilt=()=>sign()*(1+2*draw());
    const degrees=[tilt(),tilt(),joint?6*sign():0];
    const shift=scale(normalize(arr(3,()=>draw()-.5)),joint ? .012*draw() : 0);
    const change=name===condition || condition==="both" || joint;
    return {angles:scale(degrees,change?Math.PI/180:0),shift};
  });
}

function detector(seed,kind,settings,mode) {
  const draw=random(seed+7201),noise=()=>[draw()-.5,draw()-.5];
  const reg=new Registration(mode);
  let paired=0,frames=0;
  const outside=moved(external,settings[0]);
  function mark(packet,q,i,start,ball) {
    const hand=moved(wrist(q),settings[1]);
    // Project with actual poses only inside the renderer.
    function points(p) {
      return [capture(outside,p,noise()),capture(hand,p,noise())];
    }
    const uv=points(ball),face=points(pose(q).slice(0,3));
    const fingers=points(add(kind==="drop"?start:ball,[.027,.002,.004]));
    packet.outside=uv[0];
    packet.hand=uv[1];
    if (kind!=="missing" || i<0)
      packet.marker={outside:fingers[0],hand:fingers[1],enc:packet.enc};
    frames++;
    if (uv.every(Boolean)) paired++;
    if (mode==="exact") {
      // Assisted arm alone receives extrinsics. Its wrist pose is still
      // reconstructed from the noisy exposure-time encoder measurement.
      const cameras=[outside,moved(wrist(packet.enc),settings[1])];
      packet.registered=cameras;
      if (packet.marker) packet.marker.registered=cameras;
    } else if (mode!=="stale") reg.apply(packet,face);
  }
  return {mark,stats:()=>({frames,paired,marks:reg.marks.length})};
}

const modes=["stale","pixel","rotate","exact"];
const tests=["nominal","external","wrist","both","compound"];

function deck() {
  const draw=random(70800);
  return bodies.flatMap((_,b)=>arr(4,q=>{
    for (let i=0;i<500;i++) {
      const seed=Math.floor(draw()*4294967296),[x,y]=offer(seed).velocity;
      if (Number(x>0)+2*Number(y>0)===q) return {seed,b};
    }
    throw Error("Unbalanced panel");
  }));
}

function run(table,optics,gain,seed,b,condition,mode,kind) {
  const rig=detector(seed,kind,perturb(seed,condition),mode);
  const opts={adapter:new Recover("proportional","original",-optics[0][3]),
    path,carry:stimulus(kind,seed).carry,mark:rig.mark};
  const {details}=episode(table,optics,gain,...bodies[b],seed,"execution",kind,opts);
  return {details,...rig.stats()};
}

function selfCheck() {
  const u=normalize([.4,-.6,1]),v=normalize([-.35,-.8,1]),turn=align(u,v);
  check(norm(minus(turn(u),v))<1e-12 && Math.abs(norm(turn(v))-1)<1e-12,"Bearing alignment");
  const uv=project(external,expected);
  for (const mode of ["rotate","pixel"]) {
    const repair=corrector(mode,external,add(uv,[17,-12]));
    check(norm(minus(repair(add(uv,[17,-12])),uv))<1e-8 && repair(null)===null,"Anchor");
    const r=new Registration(mode);
    const packet=()=>({outside:uv,hand:uv});
    for (let j=0;j<5;j++) r.apply(packet(),[uv,uv]);
    r.apply(packet(),[uv,null]);
    check(!r.fit,"Missing sample counted");
    r.apply(packet(),[uv,uv]);
    check(r.fit,"No fit at six samples");
  }
}

function analyze(table,optics,gain) {
  selfCheck();
  const scores={},rows=[],waiting=[],offers=deck();
  for (const condition of tests) {
    const data={};
    for (const mode of modes) {
      const all=offers.map(({seed,b})=>run(table,optics,gain,seed,b,condition,mode,"drop"));
      const ds=all.map(t=>t.details);
      data[mode]={...summarize(ds),four:ds.filter(d=>d.count>=4).length,failedFit:all.filter(t=>t.marks<6).length,
        noWrite:ds.filter(d=>d.write==null).length,
        pairedPixels:mean(all.map(t=>t.paired/t.frames)),
        readyAfterOff:ds.filter(d=>d.settled && d.end==="off").length};
      all.forEach(({details:d,marks,paired,frames},i)=>{
        rows.push({condition,mode,i,marks,paired,frames,trigger:d.trigger,write:d.write,motion:d.motion,
          count:d.count,end:d.end,settled:d.settled});
      });
    }
    scores[condition]=data;
  }
  for (const c of ["both","compound"]) for (let b=0;b<4;b++) {
    for (const [i,k] of ["hold","lower","carry","accelerate","missing"].entries()) {
      const seed=70810+5*b+i+(c==="both"?0:20);
      const probes={};
      for (const mode of modes) {
        const {details:d,marks}=run(table,optics,gain,seed,b,c,mode,k);
        probes[mode]={trigger:d.trigger,write:d.write,motion:d.motion,marks};
      }
      waiting.push({seed,condition:c,b,kind:k,probes});
    }
  }
  const aim={},falseWrites={};
  for (const mode of modes) {
    const sum=key=>["external","wrist","both"].reduce((s,c)=>s+scores[c][mode][key],0);
    aim[mode]={two:sum("two"),four:sum("four"),wrote:sum("wrote"),early:sum("early")};
    falseWrites[mode]=waiting.filter(t=>t.probes[mode].write!=null).length;
    if (["stale","exact"].includes(mode))
      for (const c of tests) scores[c][mode].failedFit=null;
  }
  check(modes.every(k=>Number.isFinite(aim[k].four)),"Missing four-hit aggregate");
  const sufficient=k=>falseWrites[k]===0 && aim[k].two>=.75*aim.exact.two &&
    aim[k].two>=aim.stale.two+6 && scores.nominal[k].two>=scores.nominal.exact.two-2;
  const gates={rotation:sufficient("rotate") && aim.rotate.two>=aim.pixel.two+2,
    pixel:sufficient("pixel"),compound:scores.compound.rotate.two>scores.compound.exact.two-4};
  check(rows.length===320 && waiting.length===40,"Coverage incomplete");
  return {gates,aim,falseWrites,scores,offers:offers.map(t=>({...t,ball:offer(t.seed),
    compound:perturb(t.seed,"compound")})),rows,waiting};
}

function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
