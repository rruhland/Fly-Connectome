"use strict";
// CL902. Only quantized encoder readings and accepted requests enter the fit.
const {degrees, ready}=require("./delayed_contacts.cjs");
const {check, minus, scale}=require("./action_identity.cjs");
const {Motion}=require("./motion_credit.cjs");

class Practice {
  constructor() {
    this.axes=[new Motion(),new Motion(),new Motion()];
    this.last=[0,0,0,0,0];
  }
  observe(q,issued) {
    const angle=scale(minus(q,ready),degrees);
    this.axes.forEach((axis,i)=>{
      axis.observe(angle[i+1],true);
      axis.accept(issued[i+1]-this.last[i+1]);
    });
    this.last=issued.slice();
  }
  transfer(control,role) {
    if(role==="cold") return;
    if(role==="locked") control.role="frozen";
    control.tracks.forEach((target,i)=>{
      const m=this.axes[role==="cross"?(i+1)%3:i];
      target.A=m.A.map(row=>row.slice());
      target.b=m.b.slice();
      target.weights=m.weights.slice();
    });
  }
}

function experiment(role,delay) {
  // Private simulation harness. Extend only the response curve, including
  // its intermediate knots, without changing the public command clock.
  const {Plant}=require("./lag_probe.cjs");
  const advance=Plant.prototype.advance;
  Plant.prototype.advance=function(sent) {
    if(delay && !this.steps.length) this.response=this.response.map(r=>[0,...r]);
    return advance.call(this,sent);
  };
  const drive=require("./drive_gain.cjs"), flight=require("./flight_direction.cjs");
  const {actor}=flight, {plant}=drive;
  let control;
  flight.actor=(name,calibration,configure)=>actor(name,calibration,c=>{
    configure(c);
    control=c;
  });
  // CL898 constructs exactly one actuator per offer. Its first 180
  // exchanges execute the empty circuit before preparation begins.
  drive.plant=(policy,...args)=>{
    const memory=new Practice();
    let reads=0;
    return plant((obs,q)=>{
      const result=policy(obs,q);
      if(reads<180) {
        check(obs===null,"Expected empty circuit");
        memory.observe(q,result.issued);
        if(++reads===180 && control) memory.transfer(control,role);
      }
      return result;
    },...args);
  };
  require("./active_ready.cjs");
}
module.exports={Practice};
if(require.main===module) {
  const role=process.env.CL902_ROLE;
  check(["warm","cold","locked","cross"].includes(role),"Unknown experiment");
  experiment(role,process.env.CL902_LAG==="1");
}
