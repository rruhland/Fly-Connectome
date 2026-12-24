"use strict";
// CL743. A transfer from encoder changes to observed height error, updated
// only after a frame arrives. All positions in mm, speeds in mm/s.
const {readFileSync}=require("node:fs");
const {Motion}=require("./motion_credit.cjs");
const {arr,check,dot,minus,scale,body}=require("./action_identity.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {solve,accumulate,zeros}=require("./desk_response.cjs");
const modes=["online","pool","frozen","reset","encoder","broken"];
const lever=scale(body(ready).tangent[2].slice(1,4),1000/degrees);
const size=8;
const copy=x=>JSON.parse(JSON.stringify(x));

class Surface {
  constructor(mode,memory=null,age=.050) {
    check(modes.includes(mode) && age>=0,"Invalid response");
    this.mode=mode;
    this.age=age;
    const prior=memory?copy(memory):{A:arr(size,()=>zeros(size)),b:zeros(size),n:0};
    this.n=prior.n;
    this.A=prior.A;
    this.b=prior.b;
    this.z=[];
    this.held=[];
    this.stamp=-Infinity;
    this.moved=false;
    this.update();
  }
  update() {
    this.coef=solve(this.A.map((row,i)=>row.map((v,j)=>v+(i===j?36:0))),this.b);
  }
  add(now,q,frames) {
    this.start??=now;
    check(Math.abs((now-this.start)*30-this.z.length)<1.e-7,"Invalid encoder clock");
    this.z.push(dot(q,lever));
    const learn=this.mode!=="encoder" && (this.mode!=="frozen" || this.n<2);
    for(const [stamp,face] of frames) {
      check(stamp>this.stamp && stamp<=now,"Unavailable face");
      this.stamp=stamp;
      if(!face) continue;
      if(this.held.length<5) {
        this.held.push(face);
        const center=k=>this.held.map(f=>f[k]).sort((a,b)=>a-b)[2];
        if(this.held.length===5) {
          this.base=center(1);
          this.scale=76/center(2);
        }
        continue;
      }
      const j=(stamp-this.start-this.age)*30;
      const y=(this.base-face[1])*this.scale-this.at(j);
      const x=this.changes(j-(this.mode==="broken"?4:0));
      if(!x.some(Boolean)) continue;
      this.moved=true;
      if(learn) {
        accumulate(this.A,this.b,x,y);
        this.update();
      }
    }
  }
  at(j) {
    if(j<=0) return this.z[0];
    check(j<=this.z.length-1+1.e-8,"Unreceived encoder");
    const i=Math.floor(j);
    return this.z[i]+(j-i)*((this.z[i+1]??this.z[i])-this.z[i]);
  }
  changes(j) {
    return arr(size,i=>this.at(j-i)-this.at(j-i-1));
  }
  speed(dz) {
    const x=this.changes(this.z.length-1);
    const next=[dz,...x.slice(0,-1)];
    return 30*(dz+dot(this.coef,minus(next,x)));
  }
  save() {
    const n=this.n+Number(this.moved);
    const f=this.mode==="reset"?0:(["online","broken"].includes(this.mode)&&this.moved ? .4 : 1);
    return {n,A:this.A.map(row=>scale(row,f)),b:scale(this.b,f)};
  }
}

class Forecast {
  constructor(surfaces) {
    this.surfaces=surfaces;
    this.tracks=arr(3,()=>new Motion());
    this.last=zeros(3);
  }
  read({now,q,frames,u}) {
    for(const s of this.surfaces) s.add(now,q,frames);
    const v=this.tracks.map((m,i)=>{
      m.observe(q[i],true);
      m.accept(u[i]-this.last[i]);
      return dot(m.weights,m.inputs);
    });
    this.last=u;
    const dz=dot(v,lever);
    return Object.fromEntries(this.surfaces.map(s=>[s.mode,s.speed(dz)]));
  }
}

function series(bouts,build=(mode,memory)=>new Surface(mode,memory)) {
  let memory={};
  return bouts.map(bout=>{
    const surfaces=modes.map(m=>build(m,memory[m]));
    const model=new Forecast(surfaces);
    const out=bout.map(t=>model.read(t));
    memory=copy(Object.fromEntries(surfaces.map(s=>[s.mode,s.save()])));
    return out;
  });
}
module.exports={Surface,Forecast,series,modes,lever};
if(require.main===module) process.stdout.write(JSON.stringify(series(JSON.parse(readFileSync(0,"utf8")))));
