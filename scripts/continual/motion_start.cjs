"use strict";
// Only the three public encoder vectors at rest are read here.
const {pose,ready,degrees}=require("./delayed_contacts.cjs");
const q=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
process.stdout.write(JSON.stringify(q.map(row=>pose(row.map((v,i)=>ready[i]+v/degrees)))));
