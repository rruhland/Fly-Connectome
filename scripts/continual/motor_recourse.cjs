"use strict";
// CL1667. Public readout from two learned value tables. The scorer and
// simulator are offline. The gains produce joint rates on every read.
const base=require("./rate_feedback.cjs");
const renew=require("./renew_motion.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const path=require("node:path"),fs=require("node:fs"),zlib=require("node:zlib");
const {start,revision,early,late,backed,credit}=JSON.parse(zlib.gunzipSync(
  fs.readFileSync(path.join(__dirname,"../../artifacts/cl1667_motor_recourse/fit.json.gz"))));
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
function vote(cues,query,table) {
  const d=cues.map(q=>q.reduce((s,x,k)=>s+(x-query[k])**2,0));
  const low=Math.min(...d),score=table[0].map(()=>0);
  table.forEach((row,i)=>{
    const w=Math.exp(-.5*(d[i]-low));
    row.forEach((v,j)=>{score[j]+=w*v;});
  });
  return score.indexOf(Math.max(...score));
}
function basis(h,times,w){
  const p=times.map(t=>Math.exp(-.5*((h-t)/1.6)**2));
  return p.reduce((s,v,i)=>s+v*w[i],0)/Math.max(1,p.reduce((s,v)=>s+v,0));
}
class Policy {
  constructor(mode) {
    if(!["flex","early","fixed","reset"].includes(mode))throw Error("Missing condition");
    this.mode=mode;
    this.track=[];
    this.a=this.b=null;
  }
  read(h,speed,ratio,body,origin,obs,low,revised) {
    if(this.a===null) {
      this.t=[mean(origin)/7,h/1.15,speed/.29,mean(body)/.18];
      this.a=vote(start,this.t,backed);
    }
    if(this.b===null){
      const track=this.track;
      for(const p of obs.samples){
        if(p && p.t<=low+.136 && (!track.length||p.t>track.at(-1).t))track.push(p);
      }
      if(revised) {
        const u=track.at(-1),v=track.at(-2);
        const y=u?u.y:0,dy=v?(u.y-v.y)/Math.max(.030,u.t-v.t):0;
        const q=[...this.t.map(x=>x*.8),ratio/.091,h/1.65,
                 .86*clamp(y/.025,-1.5,1.5),.86*clamp(dy/.18,-1.5,1.5)];
        this.b=this.mode==="early"?0:vote(revision,q,credit.map(row=>row[this.a]));
      }
    }
    return this.b===null?basis(h,[8,5,2],early[this.a]):basis(h,[3,0,-3,-6,-9,-12],late[this.b]);
  }
}
const initial=renew.run;
let actor,origin,body,update,log,obs;
renew.run=function(header,sample){
  log=null;
  if(header&&!header.pause){
    actor=new Policy(header.adjust);
    update=obs=null;
    body=header.local.response;
  }
  if(sample)obs=sample.obs??sample;
  const out=initial(header,sample);
  if(header&&!header.pause)origin=out.origin.slice(1,4).map(x=>x/step);
  if(header?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receipt.call(this,issued);
      if(!update&&e.count===1&&e.last&&e.ratio!=null)update={time:e.last.time,ratio:e.ratio};
      const speed=o.rise/o.ratio;
      const at=update?.time??(o.time+2*speed*(.55-o.ratio)/gravity);
      const h=(at-e.tick/60)*30,ratio=update?.ratio??.55,limit=update&&h<=0?4:7;
      const bank=this.learner,accept=bank.accept;
      const u=bank.sent.slice(1,4).map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      const extra=actor.read(h,speed,ratio,body,origin,obs,o.time-2*o.rise/gravity,!!update);
      const {raw}=base.rates(h,speed,ratio,body,origin,u,v,limit);
      const d=raw.map((r,i)=>clamp(Math.round(r+extra+.32*v[i]-.10*u[i]),
                              Math.max(-8,v[i]-limit),Math.min(8,v[i]+limit)));
      log={a:actor.a,b:actor.b,extra,d};
      bank.accept=next=>{
        this.tracks.forEach((m,i)=>{
          const value=(u[i]+d[i])*step;
          m.inputs[0]+=value-next[i+1];
          next[i+1]=value;
        });
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return log?{...out,recourse:log}:out;
};
module.exports={Policy,run:base.run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(base.run(role,sample))+"\n");
});
