"use strict";
// CL1246. Reassociate only prior response curves, never commands or encoders.
const player=require("./compact_transfer.cjs");
const {Observer}=require("./position_response.cjs");

function choose(rows,bank){
  if(rows.length<4)throw Error("Insufficient setup history");
  const loss={};
  let best=null;
  for(const k of ["reference","mean","021","102","wrong","201","210"]){
    const w=bank[k];
    if(w.length!==24 || !w.every(Number.isFinite))throw Error("Invalid joint response");
    const residual=rows.map(({q},i)=>q.map((x,j)=>{
      for(let t=0;t<Math.min(i,8);t++) x-=rows[i-1-t].u[j]*w[8*j+t];
      return x;
    }));
    let error=0;
    for(let i=3;i<rows.length;i++)
      for(let j=0;j<3;j++)error+=Math.abs(residual[i][j]-residual[i-3][j]);
    loss[k]=error/(3*(rows.length-3));
    if(!Number.isFinite(loss[k]))throw Error("Invalid setup measurements");
    if(best===null || loss[k]<loss[best])best=k;
  }
  if(best===null)throw Error("Missing response candidates");
  return {best,loss};
}

function fit(rows,bank,P){
  const choice=choose(rows,bank);
  const observer=new Observer({mean:bank[choice.best],P},false);
  for(const {u,q} of rows){
    observer.observe(q);
    observer.accept(u);
  }
  return {choice,observer};
}

function run(role,sample){
  if(!role?.commands?.length)return player.run(role,sample);
  const accept=Observer.prototype.accept;
  const rows=[];
  let choice;
  Observer.prototype.accept=function(u){
    accept.call(this,u);
    if(choice)return;
    rows.push({q:this.last.slice(),u:u.slice()});
    if(rows.length===role.commands.length){
      // Only completed preparation reads. Future commands and images are unknown.
      Observer.prototype.accept=accept;
      const fitted=fit(rows,role.responses,role.response.P);
      choice=fitted.choice;
      Object.assign(this,fitted.observer);
    }
  };
  try{
    const out=player.run(role,sample);
    if(!choice)throw Error("Missing preparation");
    return {...out,choice};
  }finally{Observer.prototype.accept=accept;}
}
module.exports={run,fit,choose};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
