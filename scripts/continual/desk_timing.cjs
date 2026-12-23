"use strict";

// CL695. Diagnostic only. No device I/O or motor commands.
function requireThat(ok, message) {
  if (!ok) throw new Error(message);
}

// The two normalized Desk 65 extracts have no quoted fields.
function rows(csv) {
  requireThat(!csv.includes('"'), "Unexpected quoted field");
  const [head, ...data] = csv.trim().split(/\r?\n/);
  const keys = head.split(",");
  return data.map(line => {
    const values = line.split(",");
    requireThat(values.length === keys.length, "Unexpected column count");
    return Object.fromEntries(keys.map((key, j) => {
      const v = values[j];
      return [key, v === "" ? null : Number.isFinite(+v) ? +v : v];
    }));
  });
}

function median(xs) {
  const v = xs.filter(Number.isFinite).sort((a,b) => a-b);
  requireThat(v.length > 0, "No measurements");
  return (v[Math.floor((v.length-1)/2)] + v[Math.floor(v.length/2)]) / 2;
}

function ordered(samples) {
  for (let i=0; i<samples.length; ++i) {
    const s = samples[i], prev = samples[i-1];
    requireThat(Number.isFinite(s.frame_ms) && Number.isFinite(s.read_ms)
      && s.frame_ms <= s.read_ms && (!prev ||
        (prev.read_ms <= s.read_ms && prev.frame_ms < s.frame_ms)), "Bad clock order");
  }
  return samples.filter(s => s.read_ms >= 0);
}

function largeMarks(samples) {
  const large = samples.filter(s => s.ball_radius_ratio > 1.45);
  const repeated = [];
  for (let i=1; i<samples.length; ++i) {
    const s = samples[i], prev = samples[i-1];
    if (s.ball_radius_ratio > 1.45 && s.ball_radius_ratio === prev.ball_radius_ratio
        && [s.dx_r,s.gap_r,prev.dx_r,prev.gap_r].every(Number.isFinite)
        && (s.dx_r !== prev.dx_r || s.gap_r !== prev.gap_r)) {
      repeated.push([prev.frame_ms,s.frame_ms,s.ball_radius_ratio]);
    }
  }
  return {count:large.length, early:large.some(s=>s.read_ms<=150), repeated};
}

// Deliberately omit size, wrist, absolute image motion and edge gates.
// Only observed ball/face points can contribute. No filling through gaps.
function separation(samples, up, down) {
  let prev, approaching = false, rise;
  for (const s of samples) {
    if (!s.face || !s.point || !Number.isFinite(s.gap_r) || !Number.isFinite(s.dx_r)) {
      if (rise) break;
      prev = undefined;
      approaching = false;
      continue;
    }
    if (prev && s.frame_ms - prev.frame_ms >= 15 && s.frame_ms - prev.frame_ms <= 85) {
      const change = s.gap_r - prev.gap_r;
      if (change < -down) {
        if (rise) return {rise, descent:s};
        approaching = true;
      } else if (!rise && approaching && prev.gap_r < 3.8 && s.gap_r > 2.2 && change > up) {
        rise = s;
      }
    } else {
      approaching = false;
      if (rise) break;
    }
    prev = s;
  }
  return {rise, descent:null};
}

function analyze(attemptsCsv, opticalCsv) {
  const attempts = rows(attemptsCsv).filter(a=>a.build===8), optical = rows(opticalCsv);
  requireThat(attempts.length===8 && optical.length===225, "Wrong source");
  const onset = Object.fromEntries(["elbow","wrist","shoulder"].map(axis=>{
    const xs = attempts.map(a=>a[axis+"_ms"]).filter(Number.isFinite);
    return [axis,{n:xs.length,median_ms:median(xs)}];
  }));
  const sizes = {}, clips = {};
  // Desk 65's manually reviewed second near-face table frames. Audit only.
  const low = {51:303.11,52:389.11};
  const rounded = t => Math.round(100*t)/100;
  for (const a of attempts) {
    const samples = ordered(optical.filter(s=>s.id===a.id));
    requireThat(samples.length>0,"Missing trial");
    sizes[a.id] = largeMarks(samples);
    if (!a.paired_clip) continue;
    const deadline = low[a.id];
    requireThat(samples.some(s=>s.frame_ms===deadline),"Missing reviewed frame");
    clips[a.id] = {};
    for (const [name,up,down] of [["nominal",.35,.16],["sign",0,0],["strict",.5,.5]]) {
      const events = separation(samples,up,down);
      const detail = {};
      for (const [stage,s] of Object.entries(events)) {
        detail[stage] = s ? {frame_ms:s.frame_ms,read_ms:s.read_ms,
          margins_ms:[0,20,40].map(age=>rounded(deadline-age-s.read_ms)),
          slack_ms:Object.fromEntries(Object.entries(onset).map(([axis,v])=>
            [axis,rounded(deadline-s.read_ms-v.median_ms)]))} : null;
      }
      clips[a.id][name]=detail;
    }
  }
  const paired=Object.values(clips);
  requireThat(paired.length===2,"Wrong paired sample");
  return {onset,sizes,clips,early_priority:paired.every(c=>
    c.nominal.descent && c.nominal.descent.slack_ms.elbow<0)};
}

function selfCheck() {
  function rejects(samples) {
    try { ordered(samples); } catch { return true; }
    return false;
  }
  const points = [7, 3, 4, 2].map((gap_r,i)=>({frame_ms:i*32, read_ms:i===2?96:i*32,
    face:1, point:1, gap_r, dx_r:0, ball_radius_ratio:i===0?1.52:1}));
  const ordinary = separation(ordered(points), .35,.16);
  requireThat(ordinary.rise.read_ms===96 && ordinary.descent.read_ms===96, "Batch availability");
  requireThat(rejects([...points,points[3]]) && rejects([{frame_ms:3,read_ms:1}]),"Bad timestamps");
  for (const index of [1,2]) {
    const blank = points.map((v,j)=>j===index?{...v,point:0}:v);
    requireThat(!separation(blank,.35,.16).rise, "Invented a point");
  }
  const held = points.map(x=>({...x,gap_r:3}));
  requireThat(!separation(held,.35,.16).rise,"Stationary input");
  const noReturn = points.map((v,j)=>j===3?{...v,face:0}:v);
  requireThat(!separation(noReturn,.35,.16).descent,"Skipped a gap");
  const enlarged = points.map(x=>({...x,ball_radius_ratio:1.52}));
  requireThat(largeMarks(enlarged).repeated.length===3 && !largeMarks(held).repeated.length,
    "Repeated radius with changing gap");
}

function main(load, write) {
  selfCheck();
  const result=analyze(load("attempts.csv"),load("optical.csv"));
  write(JSON.stringify(result,null,2)+"\n");
}

if (require.main === module) {
  const {execFileSync} = require("node:child_process");
  const root = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/";
  main(name=>execFileSync("git",["show",root+name],{encoding:"utf8"}),s=>process.stdout.write(s));
}
