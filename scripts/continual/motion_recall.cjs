"use strict";
// CL740. Preserve completed bouts separately. Every loaded model also
// adapts on the current prefix. Commands and measured angles are degrees.
const {readFileSync}=require("node:fs");
const {Motion}=require("./motion_credit.cjs");
const {arr,dot,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const copy=x=>JSON.parse(JSON.stringify(x));
const modes=["reset","frozen","pool","recall","scrambled"];

function load(snapshot,rotate) {
  const axes=arr(3,i=>{
    const m=new Motion();
    if(snapshot) {
      const {A,b}=copy(snapshot[rotate?(i+1)%3:i]);
      m.A=A;
      m.b=b;
      m.weights=solve(A,b);
    }
    return m;
  });
  return {axes,score:0};
}

class Recall {
  constructor(mode,archive=[]) {
    check(modes.includes(mode),"Unknown motion control");
    this.mode=mode;
    this.archive=copy(archive);
    this.items=archive.map(m=>load(m,mode==="scrambled"));
    if(!archive.length || mode!=="pool") this.items.unshift(load(null));
    this.last=null;
    this.sent=[0,0,0];
    this.active=false;
    this.mix();
  }
  mix() {
    const max=Math.max(...this.items.map(m=>m.score));
    const p=this.items.map(m=>Math.exp(m.score-max)),total=p.reduce((s,v)=>s+v);
    this.mass=p.map(x=>x/total);
    this.weights=arr(3,j=>arr(8,k=>dot(this.mass,this.items.map(m=>m.axes[j].weights[k]))));
  }
  observe(q) {
    const x=this.items[0].axes.map(m=>m.inputs);
    const predicted=x.map((u,i)=>dot(u,this.weights[i]));
    const current=this.last?minus(q,this.last):null;
    for(const m of this.items) {
      if(current) {
        const e=minus(current,m.axes.map((a,i)=>dot(x[i],a.weights)));
        // A bounded likelihood score for this read. One atypical vibration
        // need not permanently discard a previously useful response.
        m.score=.94*m.score-Math.min(6,dot(e,e)/(2*.09**2));
      }
      m.axes.forEach((a,i)=>a.observe(q[i],this.mode!=="frozen"));
    }
    this.last=q;
    this.mix();
    return {predicted,current,pending:x.some(u=>u.some(Boolean)),mass:this.mass,weights:this.weights};
  }
  accept(issued) {
    const delta=minus(issued,this.sent);
    this.active ||= delta.some(Boolean);
    for(const m of this.items) m.axes.forEach((a,i)=>a.accept(delta[i]));
    this.sent=issued;
  }
  save() {
    if(!this.active || ["reset","frozen"].includes(this.mode)) return this.archive;
    const bout=this.items[0].axes.map(({A,b})=>({A,b}));
    return copy(this.mode==="pool"?[bout]:[...this.archive,bout]);
  }
}
module.exports={Recall,modes};
if(require.main===module) {
  const bouts=JSON.parse(readFileSync(0,"utf8"));
  const out={};
  for(const mode of modes) {
    let archive=[];
    out[mode]=bouts.map(bout=>{
      const learner=new Recall(mode,copy(archive)),other=new Recall(mode,archive);
      const trace=bout.map(({q,u})=>{
        const obs=learner.observe(q);
        check(JSON.stringify(obs)===JSON.stringify(other.observe(q)),"Reload mismatch");
        learner.accept(u);
        other.accept(u);
        return obs;
      });
      archive=learner.save();
      return {trace,stored:archive.length};
    });
  }
  process.stdout.write(JSON.stringify(out));
}
