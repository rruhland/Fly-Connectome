"use strict";
// CL1575. Replace only the active response prior, then keep learning.
require("./renew_motion.cjs");
const source=require("./position_response.cjs");
let donor=null;
const Parent=source.Observer;
source.Observer=class extends Parent {
  observe(q,update=true){
    if(donor){
      if(this.last!==null)throw Error("Late exchange");
      this.w=donor.mean.slice();
      this.P=donor.P.map(row=>row.slice());
      donor=null;
    }
    return super.observe(q,update);
  }
};
const active=require("./settle_credit.cjs");
source.Observer=Parent;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.swapPrior){
    if(donor || role.pause)throw Error("Invalid exchange");
    donor=role.swapPrior;
    delete role.swapPrior;
  }
  process.stdout.write(JSON.stringify(active.run(role,sample))+"\n");
});
