"use strict";

// CL700. Pure calculation on joint vectors in degrees. No motor interface.
// One observation for each completed exchange, no invented intermediate reads.
const {solve,accumulate,requireThat,zeros,minus}=require("./desk_response.cjs");

const step=360/4096;
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(x,hi));
const quantize=x=>Math.round(x/step)*step;
const size=8;
function newMemory(n=3) {
  return Array.from({length:n},()=>({
    A:zeros(size).map((_,i)=>zeros(size).map((_,j)=>+(i===j))),b:zeros(size),observed:0
  }));
}

function delay(memory) {
  return memory.map(({A,b})=>clamp(solve(A,b).reduce((a,v)=>a+v,0),0,4));
}

// Reference convention: desired angles and observations share an origin.
// Static offset and gain errors are not identifiable as delays here.
class Execution {
  constructor(memory,mode="learn") {
    requireThat(["learn","rotate","freeze","none","lead","feedback"].includes(mode),"Unknown role");
    this.mode=mode;
    this.memory=memory;
    this.n=memory.length;
    this.inputs=memory.map(()=>zeros(size));
    this.sent=zeros(this.n);
    this.past=[zeros(this.n),zeros(this.n)];
    this.error=zeros(this.n);
    this.ready=false;
  }
  observe(q) {
    requireThat(q.length===this.n && q.every(Number.isFinite),"Invalid encoders");
    const gap=minus(this.sent,q);
    if (this.ready && ["learn","rotate"].includes(this.mode)) {
      this.memory.forEach((m,a)=>{
        const j=this.mode==="rotate"?(a+this.n-1)%this.n:a;
        accumulate(m.A,m.b,this.inputs[a],gap[j]);
        m.observed++;
      });
    }
    this.error=this.error.map((e,i)=>(e+gap[i])/2);
    this.ready=false;
  }
  request(desired) {
    requireThat(!this.ready && desired.length===this.n && desired.every(Number.isFinite),"Bad request");
    const v=minus(desired,this.past[0]).map(x=>x/2);
    const lead=this.mode==="lead"?zeros(this.n).fill(2):delay(this.memory);
    const result=desired.map((r,a)=>{
      if (this.mode==="none") return r;
      if (this.mode==="feedback") return r+this.error[a];
      return r+lead[a]*v[a];
    });
    this.past=[this.past[1],desired.slice()];
    return result;
  }
  accept(issued) {
    requireThat(!this.ready && issued.length===this.n && issued.every(Number.isFinite),"Bad receipt");
    for (let a=0;a<this.n;a++) {
      this.inputs[a].pop();
      this.inputs[a].unshift(issued[a]-this.sent[a]);
    }
    this.sent=issued.slice();
    this.ready=true;
  }
}

function limitWrite(desired,previous) {
  const bound=Math.floor(3/step)*step;
  return desired.map((v,j)=>clamp(quantize(v),Math.max(-bound,previous[j]-8*step),
    Math.min(bound,previous[j]+8*step)));
}

module.exports={newMemory,delay,Execution,limitWrite,clamp,quantize,step};
