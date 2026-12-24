"use strict";
// CL893. Only move the deadline used for the current pitch increment.
const {check,dot}=require("./action_identity.cjs");
const {listen}=require("./response_controls.cjs");
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {create}=require("./rebound_power.cjs");

function shift(w,history,q,h,incoming) {
  const predicted=q.map((x,j)=>history[j].reduce((s,change,k)=>
    s+change*(effects(w[j],k+1+h)[0]-effects(w[j],k+1)[0]),x));
  return .030*dot(predicted,lever)/incoming;
}

function actor(header) {
  const mode=header.method;
  check(["learned","fixed","clock"].includes(mode) && header.memory===null,"Unknown method");
  const fixed=[0,1,2].map(j=>header.initial.mean.slice(j*8,j*8+8));
  return create({...header,method:"plain"},control=>{
    const read=control.readout;
    control.readout=(w,history,q,h,...args)=>{
      const e=control.effect;
      if(!e.count || e.cue || !e.last) return read(w,history,q,h,...args);
      const delta=mode==="clock"?1:shift(mode==="fixed"?fixed:w,history,q,h,e.last.incoming);
      const used=h+delta>0 && h+delta<=14?h+delta:h;
      return {...read(w,history,q,used,...args),delta,used};
    };
  });
}
module.exports={actor,shift};
if(require.main===module) listen(actor);
