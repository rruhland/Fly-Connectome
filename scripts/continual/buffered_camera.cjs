"use strict";
// CL1676. Keep the CL1667 execution path. Substitute only the value tables
// at query time, using public cues and exactly the same rate repertoire.
const prior=require("./motor_recourse.cjs");
const {clamp}=require("./execution_memory.cjs");
const path=require("node:path"),fs=require("node:fs"),zlib=require("node:zlib");
function read(folder){
  const data=fs.readFileSync(path.join(__dirname,"../../artifacts",folder,"fit.json.gz"));
  return JSON.parse(zlib.gunzipSync(data));
}
const {start,revision}=read("cl1667_motor_recourse");
const {backed,credit}=read("cl1675_contact_span").fits.span;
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
const evaluate=prior.Policy.prototype.read;
prior.Policy.prototype.read=function(h,speed,ratio,body,origin,obs,low,revised){
  if(this.a===null) {
    this.t=[mean(origin)/7,h/1.15,speed/.29,mean(body)/.18];
    this.a=vote(start,this.t,backed);
  }
  if(revised && this.b===null){
    const track=this.track;
    for(const p of obs.samples){
      if(p && p.t<=low+.136 && (!track.length||p.t>track.at(-1).t))track.push(p);
    }
    const u=track.at(-1),v=track.at(-2);
    const y=u?u.y:0,dy=v?(u.y-v.y)/Math.max(.030,u.t-v.t):0;
    const q=[...this.t.map(x=>x*.8),ratio/.091,h/1.65,
             .86*clamp(y/.025,-1.5,1.5),.86*clamp(dy/.18,-1.5,1.5)];
    this.b=vote(revision,q,credit.map(row=>row[this.a]));
  }
  return evaluate.call(this,h,speed,ratio,body,origin,obs,low,revised);
};
module.exports=prior;
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(prior.run(role,sample))+"\n");
});
