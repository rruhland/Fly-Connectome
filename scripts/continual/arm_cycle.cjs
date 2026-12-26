"use strict";
require("./cycle_actuator.cjs").install();
const player=require("./response_match.cjs");
const {Observer}=require("./position_response.cjs");
const {step}=require("./execution_memory.cjs");

function choose(previous,rows,weights,prior,remember){
  // Remove the initial held level. At least eight unchanged commands before
  // the preparation eliminate any contribution from the initial history.
  const u0=rows[9].u;
  const prep=rows.slice(10).map(({u,q})=>({u:u.map((v,j)=>v-u0[j]),q}));
  const {loss}=player.choose(prep,weights);
  const keys=Object.keys(loss);
  const base=Math.min(...Object.values(loss));
  const likelihood=keys.map(k=>Math.exp(-20*(loss[k]-base)/step));
  const p=likelihood.map((x,i)=>x*(remember?.8*prior[keys[i]]+.2/keys.length:1));
  const sum=p.reduce((a,b)=>a+b);
  const active=prep.some(r=>r.u.some(Boolean));
  const best=active?keys[p.indexOf(Math.max(...p))]:previous;
  return {best,loss,active,probability:Object.fromEntries(keys.map((k,i)=>[k,p[i]/sum]))};
}

const save=b=>({mean:b.w.slice(),P:b.P.map(r=>r.slice())});
class Memory{
  constructor(seed,weights,cov,role){
    this.weights=weights;
    this.cov=cov;
    this.current=seed;
    this.prior=Object.fromEntries(Object.keys(weights).map(k=>[k,Number(k===seed)]));
    this.stored={};
    this.role=role;
  }
  prepare(b){
    this.b=b;
    this.stored[this.current]=save(b);
    this.history=b.u.map(r=>r.slice());
    this.last=b.last.slice();
    this.rows=[];
  }
  apply(){
    const b=this.b;
    if(this.rows.length!==70)throw Error("Incomplete preparation");
    const info=choose(this.current,this.rows,this.weights,this.prior,this.role==="recall");
    this.prior=info.probability;
    if(this.role==="fresh" || this.role==="recall"){
      this.current=info.best;
      const initial=this.stored[this.current]??{mean:this.weights[this.current],P:this.cov};
      const selected=new Observer(initial,false);
      selected.u=this.history;
      selected.last=this.last;
      for(const {q,u} of this.rows){
        selected.observe(q);
        selected.accept(u);
      }
      Object.assign(b,selected);
    }
    return {...info,used:this.current};
  }
}

let memory,pending=false;
function run(role,sample){
  if(role?.commands?.length){
    const out=player.run(role,sample);
    memory=new Memory(out.choice.best,role.responses,role.response.P,role.cycle);
    pending=false;
    return out;
  }
  if(role?.pause)pending=true;
  if(!pending)return player.run(role,sample);
  if(!role){
    pending=false;
    const association=memory.apply();
    return {...player.run(role,sample),association};
  }
  const observe=Observer.prototype.observe,accept=Observer.prototype.accept;
  let first=role.pause;
  Observer.prototype.observe=function(q,update){
    if(first){memory.prepare(this);first=false;}
    return observe.call(this,q,update);
  };
  Observer.prototype.accept=function(u){
    if(this!==memory.b)throw Error("Unexpected pitch observer");
    memory.rows.push({q:this.last.slice(),u:u.slice()});
    return accept.call(this,u);
  };
  try{return player.run(role,sample);}
  finally{Observer.prototype.observe=observe;Observer.prototype.accept=accept;}
}
module.exports={choose,run,Memory};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
