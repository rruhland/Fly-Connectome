"use strict";
// CL756. The actuator knows the disturbance, the predictor only sees the encoders.
const {policy}=require("./shaft_control.cjs");
const {listen,wrap}=require("./lift_interval.cjs");
const {bounded}=require("./bounded_response.cjs");
listen(({role,sign,swap})=>wrap(policy("center",bounded,role),sign,swap));
