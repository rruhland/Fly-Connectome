"use strict";
// CL1563. Same total pitch, more upward travel on responsive joints.
const {step}=require("./execution_memory.cjs");
const lever=[.282784,.309566,.237982];

function allocate(base,previous,response) {
  if (!Array.isArray(response)||response.length!==3||!response.every(Number.isFinite))
    throw Error("Invalid arm estimate");
  const pitch=base.slice(1,4).map(x=>x/step);
  if (pitch.some(x=>x>0)) return base;
  const before=previous.slice(1,4).map(x=>x/step);
  const low=before.map(x=>Math.max(-18,x-30));
  const q=before.map(x=>Math.min(0,x+30));
  let missing=q.reduce((s,x,i)=>s+x-pitch[i],0);
  if (missing<0||low.some((x,i)=>x>q[i])) return base;
  const gain=response.map((x,i)=>x*lever[i]);
  for (const i of [0,1,2].sort((a,b)=>gain[a]-gain[b])) {
    const d=Math.min(missing,q[i]-low[i]);
    missing-=d;
    q[i]-=d;
  }
  return missing ? base : [base[0],...q.map(x=>x*step),base[4]];
}

module.exports={allocate};
if (require.main===module) {
  // Only replace the callback captured by ready_span in this simulation process.
  const Module=require("node:module");
  const ordinary=Module.prototype.require;
  let profile,initial,player,captured=0;
  Module.prototype.require=function(name) {
    const value=ordinary.call(this,name);
    if (this.filename.endsWith("/ready_span.cjs") && name==="./remount_play.cjs") {
      captured++;
      return {...value,target:(estimate,prev,room)=>{
        const base=value.target(estimate,prev,room);
        return allocate(base,prev,profile);
      }};
    }
    return value;
  };
  try {player=require("./stopping_play.cjs");}
  finally {Module.prototype.require=ordinary;}
  if (captured!==1) throw Error("Missing preparation");
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if (role&&!role.pause) {
      const w=role.local.response.slice();
      initial??=w;
      const byMode={carry:w,prior:initial,exchange:[w[1],w[0],w[2]]};
      profile=byMode[role.reserveMode];
    }
    process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
  });
}
