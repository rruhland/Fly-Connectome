"use strict";
// CL1337. Preserve the cycling simulation in changing_arm. Change the source
// of one argument to the common pitch function, never the joint ordering.
require("./elbow_actuator.cjs").install=()=>{};
const motor=require("./lift_choice.cjs");
const normal=motor.choice;
const {step}=require("./execution_memory.cjs");
const orders=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];

class Association {
  constructor(w){
    if(w.length!==3||w.some(a=>a.length!==8||!a.every(Number.isFinite)))throw Error("Bad response");
    this.memory=w.map(a=>a.slice());
    this.p=[1,0,0,0,0,0];
    this.idx=0;
  }
  learn(origin,prep){
    const u=prep.map(r=>r.issued.slice(1,4).map((x,j)=>x-origin[j]));
    const q=prep.map(r=>r.encoder.slice(1,4));
    const loss=orders.map(order=>{
      const residual=q.map((row,i)=>row.map((x,j)=>{
        const kernel=this.memory[order[j]];
        for(let k=0;k<Math.min(i,8);k++)x-=kernel[k]*u[i-k-1][j];
        return x;
      }));
      let total=0;
      for(let i=3;i<q.length;i++)for(let j=0;j<3;j++)total+=Math.abs(residual[i][j]-residual[i-3][j]);
      return total/(3*(q.length-3));
    });
    if(!loss.every(Number.isFinite))throw Error("Bad preparation");
    const weight=this.p.map((a,i)=>(.8*a+.2/6)*Math.exp(-20*(loss[i]-Math.min(...loss))/step));
    const sum=weight.reduce((a,b)=>a+b,0);
    this.p=weight.map(x=>x/sum);
    this.idx=this.p.indexOf(Math.max(...this.p));
    return {loss,p:this.p,idx:this.idx};
  }
  read(){
    return orders[this.idx].map(i=>this.memory[i].slice(0,3).reduce((a,b)=>a+b,0));
  }
}

let memory,origin,used;
motor.choice=(fit,h,ratio,speed,body,...args)=>{
  used=memory?memory.read():body;
  return normal(fit,h,ratio,speed,used,...args);
};
const player=require("./changing_arm.cjs");
motor.choice=normal;

function run(role,sample){
  if(role?.commands?.length)memory=null;
  used=null;
  const out=player.run(role,sample);
  if(role?.pause)origin=out.idle.at(-1).issued.slice(1,4);
  if(role&&!role.pause&&memory)out.assignment=memory.learn(origin,out.prep);
  if(out.choice){
    if(!memory)memory=new Association(out.readout.weights);
    out.choice.body=used??memory.read();
  }
  return out;
}
module.exports={run,Association};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
