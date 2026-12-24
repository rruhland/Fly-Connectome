"use strict";
// CL832. Equal commands through the original CL830 actuator history.
const {plant}=require("./drive_gain.cjs");
const {createInterface}=require("node:readline");
createInterface({input:process.stdin}).on("line",line=>{
  const u=JSON.parse(line);
  const replay=[0,1,-1].map(sign=>{
    const act=plant(issued=>({issued}),sign,true);
    return u.map(x=>{
      const result=act(x);
      // The first substep may be after the read, so use the pose at read.
      const {ready,degrees,pose}=require("./delayed_contacts.cjs");
      const q=result.measured;
      const tip=pose(q.map((v,i)=>ready[i]+v/degrees)).slice(0,3);
      return [q,tip.map(v=>1000*v)];
    });
  });
  process.stdout.write(JSON.stringify(replay)+"\n");
});
