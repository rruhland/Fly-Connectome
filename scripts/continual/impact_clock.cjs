"use strict";
// CL733. The local motion of a measured angle turns orientation mismatch
// into seconds. Input time uses the camera actor's 0.5 s pre-release origin.
const {pose,ready,degrees}=require("./delayed_contacts.cjs");
const {clamp}=require("./execution_memory.cjs");
const {encoder,add,check}=require("./action_identity.cjs");

function ratio(q) {
  const p=pose(q);
  return p[4]/p[5];
}

function estimate(history,time,tilt) {
  const t=time*30,i=Math.round(t);
  if(tilt==null || i<1 || i+1>=history.length) return null;
  const slope=15*(history[i+1]-history[i-1]);
  const f=t-i,center=history[i];
  const measured=center+Math.abs(f)*(history[i+Math.sign(f)]-center);
  const shift=clamp((measured-tilt)*slope/(slope*slope+.01),-.040,.040);
  return {i,measured,tilt,slope,shift};
}

// Archive conversion exposes only the same quantized angle as the motor.
function read(row) {
  const prior=[];
  for(const r of row.trace) {
    if(r.i/30>row.at) break;
    prior.push(ratio(encoder(add(ready,r.measured,1/degrees))));
  }
  check(prior.length && prior.length===Math.round(30*(row.at+.5))+1,"Clock mismatch");
  return estimate(prior,row.time,row.tilt);
}

module.exports={estimate,ratio};
if(require.main===module) {
  const input=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
  process.stdout.write(JSON.stringify(input.map(read))+"\n");
}
