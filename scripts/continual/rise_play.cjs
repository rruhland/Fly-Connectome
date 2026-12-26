"use strict";
// CL1299. A forecast can revise a motor decision but never replaces an observation.
const player=require("./sliding_skill.cjs");
const {Joint}=require("./joint_moments.cjs");
const {clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const {w,sigma}=require("../../artifacts/cl1298_rise_update/fit.json");
function estimate(o,arrival,x,i){
  const speed=o.rise/o.ratio,lag=x.t-arrival,z=x.z-.026;
  const energy=Math.sqrt(Math.max(0,x.vz*x.vz+19.62*z))/speed;
  const input=[1,(speed-2.1)/.2,(lag-.1)/.04,(z-.045)/.025,(x.vz-.8)/.45,
               (energy-.58)/.15,i,(x.vz+9.81*(lag-.06))/speed-.6];
  const y=clamp(.63+input.reduce((a,b,j)=>a+b*w[j],0),.4,.9);
  const variance=sigma[i]**2;
  const gaussian=(d,s)=>Math.exp(-.5*d*d/(variance+s*s))/Math.sqrt(variance+s*s);
  const same=.75*gaussian(y-o.ratio,.03),changed=.25*gaussian(y-.63,.16);
  const gain=(same*.0009/(variance+.0009)+changed)/(same+changed);
  const ratio=o.ratio+gain*(y-o.ratio);
  return {...o,ratio,rise:speed*ratio,time:o.time+2*speed*(ratio-o.ratio)/gravity};
}

let first,seen,revised,marks;
function run(role,sample){
  if(role&&!role.pause){first=null;seen=0;revised=null;}
  marks=sample?.samples??[];
  const out=player.run(role,sample);
  if(role?.commands?.length){
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receive.call(this,issued);
      if(!e.count){
        first??=e.last.time;
        for(const x of marks){
          if(seen<2&&x&&x.vz>.05&&x.t>first&&x.t-first<.22)
            revised=estimate(o,first,x,seen++);
        }
      }
      if(revised)e.open=revised;
      try{return receive.call(this,issued);}finally{e.open=o;}
    };
  }
  return out;
}
module.exports={estimate,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
