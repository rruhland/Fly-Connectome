"use strict";
// CL1658. Public measurements enter a single learned rate per pitch axis.
// The CL1639 carrier has already installed its readout inside renew.run.
const base=require("./rate_feedback.cjs");
const renew=require("./renew_motion.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,quantize}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const weights=require("../../artifacts/cl1658_departure_motion/fit.json").w;
const initial=renew.run;
const narrow=x=>clamp(x,-1.5,1.5);
function lateral(track,obs,low){
  for(const p of obs.samples){
    if(p&&p.t<=low+.136&&(!track.length||p.t>track.at(-1).t))track.push({t:p.t,y:p.y});
  }
  if(!track.length)return [0,0,0];
  const slope=a=>a.length<2?0:(a.at(-1).y-a[0].y)/Math.max(.030,a.at(-1).t-a[0].t);
  const early=slope(track.filter(p=>p.t<=low+.010)),v=slope(track.slice(-2));
  return [track.at(-1).y/.025,v/.18,(v-early)/.20].map(narrow);
}
function adjust(h,ratio,side,body,gap,w){
  const b=[8,5,2,-1,-4,-7,-10].map(x=>Math.exp(-.5*((clamp(h,-20,12)-x)/1.55)**2));
  const total=Math.max(1,b.reduce((x,y)=>x+y,0));
  return body.map((a,i)=>{
    const x=[1,...side,narrow((ratio-.65)/.15),narrow((a-.45)/.32),clamp(gap[i]/16,-2,2),i-1];
    return b.reduce((z,y,j)=>z+y/total*x.reduce((s,v,k)=>s+v*w[j*8+k],0),0);
  });
}
let origin,body,revision,log,track,obs,factor;
renew.run=function(header,sample){
  log=null;
  if(header&&!header.pause){
    revision=null;
    track=[];
    obs=null;
    factor=header.direction;
    if(![-1,0,1].includes(factor))throw Error("Missing optical contrast");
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
      if(!revision&&e.count===1&&e.last&&e.ratio!=null)revision={time:e.last.time,ratio:e.ratio};
      const speed=o.rise/o.ratio;
      const at=revision?.time??(o.time+2*speed*(.55-o.ratio)/gravity);
      const h=(at-e.tick/60)*30,ratio=revision?.ratio??.55,limit=revision&&h<=0?4:7;
      const bank=this.learner,accept=bank.accept;
      const u=bank.sent.slice(1,4).map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      const gap=this.angle.map((q,i)=>origin[i]+u[i]-quantize(q+origin[i]*step)/step);
      const side=lateral(track,obs,o.time-2*o.rise/gravity).map(x=>x*factor);
      const extra=adjust(h,ratio,side,body,gap,weights);
      const {raw}=base.rates(h,speed,ratio,body,origin,u,v,limit);
      const d=raw.map((r,i)=>clamp(Math.round(r+extra[i]+.32*v[i]-.10*u[i]),
                              Math.max(-8,v[i]-limit),Math.min(8,v[i]+limit)));
      log={gap,side,extra,d};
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
  return log?{...out,departure:log}:out;
};
module.exports={adjust,lateral,run:base.run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(base.run(role,sample))+"\n");
});
