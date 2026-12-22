"use strict";
const $ = id => document.getElementById(id);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
async function post(path, body = {}) {
  const response = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body), signal:AbortSignal.timeout(3000)});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Monitor unavailable");
  return data;
}
let running = false, epoch = 0;
const mode = () => $("track").checked ? $("color").value : "preview";
const feeds = ["Tabletop view","Arm view"].map((name, i) => {
  const panel = $("view").content.firstElementChild.cloneNode(true);
  $("views").append(panel);
  const el = tag => panel.querySelector(tag);
  el("h2").textContent = name;
  const ctx = el("canvas").getContext("2d");
  let trail = [], stamp = 0;
  function clear(message) {
    stamp = 0; trail = [];
    ctx.clearRect(0,0,640,480);
    el(".message").hidden = false;
    el(".message").textContent = message;
    el(".rate").textContent = "— fps";
    el("b").textContent = "Idle";
    el("b").className = "";
    el(".position").textContent = "640 × 480";
    el(".flight").textContent = "Waiting for flight";
  }
  function draw(frame, image) {
    el(".message").hidden = true;
    if (frame.stamp - stamp > .2) trail = [];
    stamp = frame.stamp;
    ctx.drawImage(image,0,0);
    el(".rate").textContent = frame.fps.toFixed(1) + " fps";
    el(".rate").title = frame.vision?.detector || frame.mode;
    const ball = frame.ball;
    const v = frame.vision;
    let info = v?.arc ? "Learning contact level" : "Waiting for flight";
    if (v?.state) {
      const [height, speed, eta] = v.state;
      info = (height*100).toFixed(1)+" cm · "+speed.toFixed(2)+" m/s · "+Math.round(eta*1000)+" ms to level";
    }
    el(".flight").textContent = info+"  /  "+(v?.reversals || 0)+" reversals";
    el("b").className = ball ? "found" : mode() === "preview" ? "" : "searching";
    el("b").textContent = ball ? "Candidate" : mode() === "preview" ? "Preview" : "Searching";
    el(".position").textContent = ball ? "x " + ball[0] + "   y " + ball[1] + "   r " + ball[2] + " px" : "640 × 480";
    if (!ball) { trail = []; return; }
    const [x,y,r] = ball;
    if (trail.length && Math.hypot(x-trail.at(-1)[0], y-trail.at(-1)[1]) > 140) trail = [];
    trail.push(ball);
    if (trail.length > 12) trail.shift();
    ctx.save();
    ctx.shadowColor = "#001c22"; ctx.shadowBlur = 4;
    ctx.strokeStyle = "#59ffda"; ctx.lineWidth = 2.5;
    ctx.beginPath(); trail.forEach(([tx,ty]) => ctx.lineTo(tx,ty)); ctx.stroke();
    ctx.beginPath(); ctx.arc(x,y,r+5,0,Math.PI*2); ctx.stroke();
    ctx.fillStyle = "white"; ctx.beginPath(); ctx.arc(x,y,2,0,Math.PI*2); ctx.fill();
    if (v?.ahead) {
      ctx.strokeStyle = "#ffbe61"; ctx.setLineDash([6,4]);
      ctx.beginPath(); ctx.arc(...v.ahead,r,0,Math.PI*2); ctx.stroke();
    }
    ctx.restore();
  }
  async function loop(token) {
    clear("Opening camera…");
    while (running && token === epoch) {
      try {
        const frame = await post("/frame/"+i,{mode:mode(),after:stamp,fast:$("fast").checked});
        if (token !== epoch) return;
        if (!frame) { clear("Waiting for video…"); update(); continue; }
        const img = new Image();
        img.src = "data:image/jpeg;base64," + frame.jpeg;
        await img.decode();
        if (token !== epoch) return;
        if (frame.mode === mode()) draw(frame,img);
      } catch(e) {
        if (token !== epoch) return;
        clear(e.message); update(); await wait(1200);
      }
      update();
    }
  }
  return {loop,clear,stamp:()=>stamp};
});
function update() {
  const [a,b] = feeds.map(f=>f.stamp());
  $("held").disabled = $("empty").disabled = !(running && a && b);
  $("tracks").disabled = !(running && (a || b));
  $("sync").textContent = !running ? "Cameras off" : a && b ?
    Math.round(Math.abs(a-b)*1000) + " ms read skew" : "Waiting for both views";
}
async function power(on) {
  const token = ++epoch;
  running = on;
  $("power").textContent = on ? "Stop cameras" : "Start cameras";
  $("power").classList.toggle("running",on);
  if (on) feeds.forEach(f=>f.loop(token));
  else {
    feeds.forEach(f=>f.clear("Camera off"));
    post("/stop").catch(()=>{});
  }
  update();
}
$("power").onclick = () => power(!running);
$("tracks").onclick = async () => {
  try {
    const saved = await post("/tracks");
    $("trackNote").textContent = "Saved "+saved.samples+" samples without images to "+saved.file;
  } catch(e) { $("trackNote").textContent = e.message; }
};
for (const kind of ["empty","held"]) $(kind).onclick = async () => {
  try {
    const saved = await post("/save",{kind});
    $("note").textContent = "Saved " + saved.file + " · " + saved.skew_ms + " ms read skew";
  } catch(e) { $("note").textContent = e.message; }
};
let session = 0, ownLink = false;
function unlink() {
  ownLink = false;
  session++;
  $("linked").hidden = true; $("link").hidden = false;
  $("joints").replaceChildren(); $("connection").textContent = "Not linked";
  $("error").textContent = ""; $("owner").value = "";
}
$("unlink").onclick = () => {unlink(); post("/shadow",{action:"unlink"}).catch(()=>{});};
$("link").onsubmit = async event => {
  event.preventDefault();
  const owner = $("owner").value.trim(), key = ++session;
  $("owner").value = ""; $("error").textContent = "";
  $("connection").textContent = "Linking…";
  while (key === session) {
    try {
      const s = await post("/status",{owner});
      if (key !== session) return;
      ownLink = true;
      $("error").textContent = "";
      displayTelemetry(s);
    } catch(e) {
      if (key !== session) return;
      $("error").textContent = e.message;
    }
    await wait(650);
  }
};
function displayTelemetry(s) {
      $("unlink").hidden = !ownLink;
      $("link").hidden = true; $("linked").hidden = false;
      $("connection").textContent = (s.demo ? "Demo" : "SO-101") + " · " +
        (!s.connected ? "Disconnected" : s.fault ? "Fault" : s.moving ? "Moving" :
         s.owned.length === 1 ? "1 joint held" : s.owned.length ? s.owned.length + " joints held" : "Joints free");
      $("hardware").textContent = s.owned.length ? "LeLab torque on · " +
        (s.owned.length===1 ? s.owned[0].replaceAll("_"," ") : s.owned.length+" joints") :
        (s.connected ? "LeLab · Joints free" : "LeLab disconnected");
      $("health").textContent = (ownLink ? "" : "Linked via another monitor tab · ") +
        (s.aligned ? "Alignment verified" : "Alignment unverified") +
        " · Agent lease " + (s.lease ? "active" : "off") + " · " +
        (s.observed ? "Last observation " + new Date(s.observed).toLocaleTimeString() : "No observation timestamp");
      $("joints").replaceChildren(...["Pan","Shoulder","Elbow","Wrist flex","Wrist roll","Gripper"].map((label,i)=>{
        const div = document.createElement("div"), name = document.createElement("span"), value = document.createElement("strong");
        name.textContent = label;
        value.textContent = s.angles ? s.angles[i] + "°" : s.raw ? s.raw[i] + " raw" : "—";
        div.append(name,value); return div;
      }));
}
window.addEventListener("pagehide",()=>{unlink(); if(running) power(false);});

const axes = ["Pan","Shoulder","Elbow","Wrist flex","Wrist roll"].map((name,i)=>{
  const cell = document.createElement("div");
  const label = document.createElement("span"), value = document.createElement("strong");
  const canvas = document.createElement("canvas"), ctx = canvas.getContext("2d");
  canvas.width=400; canvas.height=76;
  label.textContent=name;
  cell.append(label,value,canvas);
  $("predictions").append(cell);
  return (rows,delta,sim) => {
    const values = rows.map(row=>row[i]);
    const n = sim ? Math.max(1,values.length) : 90;
    const peak = values.reduce((a,b)=>Math.abs(a)>Math.abs(b)?a:b,0);
    const v = sim ? peak : delta?.[i];
    value.textContent = v==null ? "—" : (v>0?"+":"") + v.toFixed(3)+"°";
    ctx.clearRect(0,0,400,76);
    ctx.fillStyle="#b6cac6"; ctx.fillRect(0,37,400,2);
    ctx.lineWidth=4; ctx.strokeStyle=sim?"#a9631e":"#087668";
    ctx.beginPath();
    values.forEach((y,j)=>ctx.lineTo(399*(j+n-values.length)/(n-1||1),38-48*y));
    ctx.stroke();
  };
});
const enabled = () => running && $("shadow").checked && $("track").checked;
const stages = ["1 · Paddle contact","2 · Lift 10 cm","3 · Check 5 cm","Height checked"];
const steps = ["Hold the ball on the center of the level paddle. Keep both markers visible.",
  "Lift straight up until the bottom of the ball is 10 cm above the paddle.",
  "Lower the ball to 5 cm above the paddle for an independent check."];
let latest, busy = false;
function drawShadow(s) {
  latest = s;
  const source = $("source").value;
  const sim = source.endsWith("example"), goal = source.startsWith("goal");
  const on = enabled(), data = s.telemetry;
  if (data) displayTelemetry(data);
  else if (!$("linked").hidden) {
    $("linked").hidden = true; $("link").hidden = false;
    $("joints").replaceChildren();
    $("connection").textContent="Not linked";
  }
  if (!data) $("hardware").textContent = "Telemetry not linked";
  const rows = sim ? s[source] : on ? (goal?s.goal_trace:s.trace) : [];
  axes.forEach(draw=>draw(rows||[],on?(goal?s.goal_delta:s.delta):null,sim));
  $("activity").textContent = sim ? "Archived simulation · signed peaks" : on ? s.message : "Shadow off";
  $("activity").classList.toggle("active", Boolean(!sim && on && s.delta));
  $("metrics").textContent = sim ? "Table prior · online replay" : !on || s.height==null ? "" :
    (s.stage===3?"":"≈ ") + s.height+" mm from contact  ·  "+(s.velocity??"—")+" m/s vertical";
  if (s.lateral_mm && on && !sim)
    $("metrics").textContent += " · X "+s.lateral_mm[0]+" / Y "+s.lateral_mm[1]+" mm";
  $("details").textContent = sim ? (goal ? "Goal proposals on CL694’s recorded first drop. These actions were never issued." :
    "CL694 first drop · verified action replay") :
    (s.ready ? "CL694 verified · 22 table strokes · "+s.samples.toLocaleString()+" shadow steps" : s.message) +
    (s.outside && on ? " · Pose outside sim limits" : "");
  if (goal && !sim && on && s.gain!=null)
    $("details").textContent += " · Drive ×"+s.gain+" · "+s.corrections+" flight updates";
  $("timing").textContent = !sim && on && s.age!=null ?
    "Encoder age "+s.age+" ms · Frame to result "+s.latency+" ms" : "";
  $("warning").textContent = data?.fault ? "LeLab fault · "+(data.reason || "Check follower control.") :
    !data && on ? "Link telemetry below to use real joint positions." : "";
  $("restore").hidden = !s.reference || s.stage===3;
  $("alignment").textContent = "";
  let aligned = false;
  if (s.reference && data?.angles) {
    const angles = s.reference.angles;
    const names = ["Pan","Shoulder","Elbow","Wrist flex","Wrist roll","Gripper"];
    const corrections = angles.map((a,i)=>[names[i],a,data.angles[i]])
      .filter(([,a,b])=>Math.abs(a-b)>.95).sort((a,b)=>Math.abs(b[1]-b[2])-Math.abs(a[1]-a[2]));
    aligned = !corrections.length;
    $("alignment").textContent = aligned ? "Pose matches the saved reference." : "Saved pose · "+
      corrections.map(([n,a,b])=>n+" "+b+"° → "+a+"°").join("   /   ");
  }
  $("guide").textContent = steps[s.stage] ?? ("Midpoint error "+s.error_mm+" mm. "+
    (aligned?"Try a short centered drop with the paddle stationary.":"Match the saved pose to resume height tracking."));
  $("capture").textContent=stages[s.stage];
  const v = s.views || {}, surveying = v.blades != null;
  $("surveyPanel").hidden = !s.views;
  $("survey").textContent = surveying ? "Restart survey" : "Start survey";
  $("survey").disabled = !on || busy || !data || !s.ready || sim;
  $("fit").disabled = $("survey").disabled || !surveying || v.ready || v.moved ||
    v.blades < 16 || v.pairs < 16;
  $("endSurvey").hidden = !surveying;
  $("surveyGuide").textContent = !surveying ? "Use live joint feedback and both cameras to learn 3D ball position." :
    v.moved ? "View changed. Restart the survey." :
    (v.ready ? "Fitted · " : "Collecting · ")+v.blades+" blade poses · "+v.pairs+" ball pairs"+
    (v.blade_px == null ? " · Need at least 16 each" :
      " · Blade error "+v.blade_px+" px · Views disagree by "+v.disagreement_mm+" mm");
  if (v.ready && v.grip_status)
    $("surveyGuide").textContent += (v.estimated_roll==null ? "" : " · Grip "+v.estimated_roll+"°")+
      " · "+v.grip_status;
  $("capture").disabled = !on || busy || s.stage===3 || !data || !s.ready || sim || surveying;
  $("restore").disabled = surveying;
  $("record").disabled = sim || !s.ready || !data || !s.samples;
}
$("record").onclick = async () => {
  try {
    const result = await post("/shadow",{enabled:enabled(), action:"save"});
    $("recordNote").textContent = "Saved local inputs and proposals to "+result.file;
  } catch(e) { $("recordNote").textContent = e.message; }
};
$("source").onchange = () => {if(latest) drawShadow(latest);};
for (const id of ["reset","capture","restore","survey","fit","endSurvey"]) $(id).onclick = async () => {
  const action = id==="endSurvey" ? "reset" : id;
  const note = ["survey","fit","endSurvey"].includes(id) ? "surveyError" : "calNote";
  if (busy) return;
  busy=true; $("capture").disabled=true;
  try {
    if(action==="restore" && latest.reference) {
      const [color,fast] = latest.reference.key;
      $("color").value=color; $("fast").checked=fast; $("track").checked=true;
    }
    drawShadow(await post("/shadow",{enabled:enabled(),action}));
    $("calNote").textContent="";
    $("surveyError").textContent="";
  } catch(e) { $(note).textContent=e.message; }
  finally {busy=false;}
};
async function refresh() {
  try {
    if (!busy) drawShadow(await post("/shadow",{enabled:enabled()}));
  } catch(e) {
    drawShadow({message:"Monitor unavailable",stage:0,example:[],trace:[]});
    $("warning").textContent=e.message;
  }
  await wait(running?100:550);
  refresh();
}
refresh();
