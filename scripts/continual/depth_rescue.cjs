"use strict";
// CL1882. Add the independently practiced displacement to the acquired drive.
const actor = require("./cycle_entry.cjs");
const {Clock} = require("./bounce_discovery_play.cjs");
const {clamp} = require("./execution_memory.cjs");
const drive = Clock.prototype.drive;
let mark, law, note;
Clock.prototype.drive = function(w,body,origin,u,v,...args) {
  const raw = drive.call(this,w,body,origin,u,v,...args);
  if (this.depthSign == null) {
    const y = mark ? mark.y + (1-this.phase)*this.period/30*mark.vy : null;
    this.depthSign = y!=null && Math.abs(y)>=.06 ? Math.sign(y) : 0;
    this.projection = y;
  }
  const t = clamp(1-this.phase,0,1);
  const values = raw.map((a,i)=>{
    const x = [t,4*t*(1-t),t*Math.sin(2*Math.PI*t),
               t*clamp((body[i]-.45)/.32,-1.5,1.5),t*u[i]/24,t*v[i]/8];
    return law.polarity*this.depthSign*x.reduce((s,r,j)=>s+r*law.depth[i][j],0);
  });
  note = {projection:this.projection,sign:this.depthSign,add:values};
  return raw.map((a,i)=>a+values[i]);
};
function run(role,sample) {
  if (role&&!role.pause) law=null;
  if (sample?.fromReady) {
    law=sample.fromReady.cell;
    sample.fromReady.freeze=law.freeze;
  }
  note=null;
  mark=(sample?.obs??sample)?.shaft;
  const out=actor.run(role,sample);
  return note?{...out,depthChange:note}:out;
}
module.exports={run};
if(require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
