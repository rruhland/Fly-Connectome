// Strict offline Ready v3 copies -> CL2122 Pathway. No storage, network or devices.
// Keep invalid input out of exceptions. Discard the entire batch on any failure.
(() => {
  "use strict";

  const TAU = 2 * Math.PI, TICK = TAU / 4096, STRIDE = 4.16 / (0.8 * 60);
  const EPS = 1e-8, ROUNDING = Math.PI / 4095 + EPS;
  const JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
  const MAX_BYTES = 32 * 1024 * 1024;
  const has = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);

  function need(ok) {
    if (!ok) throw new Error("Invalid Ready record.");
  }

  function bytes(text) {
    need(typeof text === "string" && text.length <= MAX_BYTES);
    let n = text.length;
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      if (c >= 0xd800 && c <= 0xdbff) {
        const other = text.charCodeAt(++i);
        need(other >= 0xdc00 && other <= 0xdfff);
        n += 2;
      } else {
        need(c < 0xdc00 || c > 0xdfff);
        n += c < 128 ? 0 : c < 2048 ? 1 : 2;
      }
    }
    need(n <= MAX_BYTES);
    return n;
  }

  // JSON.parse alone silently keeps the last occurrence of a repeated key and
  // loses the distinction between integer fields and tokens such as 3.0.
  function decode(text) {
    const fraction = new WeakMap();
    let i = 0;
    const numeric = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;

    function spaces() {
      while (i < text.length && " \r\n\t".includes(text[i])) i++;
    }
    function string() {
      const a = i;
      need(text[i++] === '"');
      while (i < text.length && text[i] !== '"') {
        if (text[i] === "\\") i++;
        i++;
      }
      need(text[i++] === '"');
      return JSON.parse(text.slice(a, i));
    }
    function read(depth, parent, key) {
      need(depth <= 96);
      spaces();
      const token = text[i];
      if (token === "[" || token === "{") {
        const list = token === "[", end = list ? "]" : "}";
        const obj = list ? [] : Object.create(null);
        i++;
        spaces();
        if (text[i] !== end) {
          for (;;) {
            if (list) {
              obj.push(read(depth + 1, obj, obj.length));
            } else {
              const name = string();
              need(!has(obj, name));
              spaces();
              need(text[i++] === ":");
              obj[name] = read(depth + 1, obj, name);
            }
            spaces();
            if (text[i] !== ",") break;
            i++;
            spaces();
          }
        }
        need(text[i++] === end);
        return obj;
      }
      if (token === '"') return string();
      if (text.startsWith("null", i)) { i += 4; return null; }
      if (text.startsWith("false", i)) { i += 5; return false; }
      if (text.startsWith("true", i)) { i += 4; return true; }
      numeric.lastIndex = i;
      const raw = numeric.exec(text);
      need(raw !== null);
      i = numeric.lastIndex;
      const n = Number(raw[0]);
      need(Number.isFinite(n));
      if (parent && Number.isInteger(n) && /[.eE]/.test(raw[0])) {
        if (!fraction.has(parent)) fraction.set(parent, new Set());
        fraction.get(parent).add(key);
      }
      return n;
    }

    const doc = read(0);
    spaces();
    need(i === text.length);
    const integer = (obj, k) => Number.isSafeInteger(obj[k]) && !fraction.get(obj)?.has(k);
    return {doc, integer};
  }

  function num(value) {
    need(Number.isFinite(value) && Math.abs(value) < 1e12);
    return value;
  }
  function rows(values) {
    need(Array.isArray(values) && values.length <= 10000);
    return values;
  }
  function vector(v, n) {
    need(Array.isArray(v) && v.length === n);
    v.forEach(num);
    return v;
  }
  function position(v, n) {
    need(vector(v, n).every(x => Math.abs(x) <= TAU));
    return v;
  }
  function equal(a, b) {
    return a.length === b.length && a.every((x, j) => x === b[j]);
  }
  function close(a, b) {
    return a.length === b.length && a.every((x, j) => Math.abs(x - b[j]) <= EPS);
  }
  function inside(v, limits, tol = EPS) {
    return limits.every(([lo, hi], j) => lo - tol <= v[j] && v[j] <= hi + tol);
  }
  function mark(v, n) {
    if (v === null) return;
    vector(v, n);
    need(Math.abs(v[0]) < 4096 && Math.abs(v[1]) < 4096);
    if (n === 3) need(0 < v[2] && v[2] < 512);
  }

  // Consume observations only in the feedback batch that received them.
  function cameras(d) {
    const samples = rows(d.samples), marks = rows(d.marks), wrist = rows(d.onset.wrist);
    const processing = rows(d.table_processing === undefined ? [] : d.table_processing);
    const center = vector(d.center, 3), seen = new Map();
    let i = 0, last = -Infinity;
    need(samples.length === marks.length && marks.length === wrist.length &&
         processing.length === samples.length);
    function take(now) {
      const start = i;
      while (i < samples.length && samples[i].sampled === now) {
        const s = samples[i], t = num(s.stamp);
        need(last < t && t <= now);
        last = t;
        const p = processing[i];
        need(Array.isArray(p) && p.length === 3 && p[0] === t && t <= num(p[1]) &&
             p[1] <= now && p[2] === true);
        need(Array.isArray(marks[i]) && marks[i].length === 3);
        const [face, ball, hand] = marks[i];
        mark(face, 2);
        mark(ball, 3);
        mark(hand, 3);
        need((hand === null) === (wrist[i] === null));
        if (hand !== null) {
          need(hand[0] >= 0 && hand[0] < 480 && hand[1] >= 0 && hand[1] < 640);
          const [stamp, end] = vector(wrist[i], 2);
          need(stamp <= end && end <= now && t - stamp < .065 && stamp <= t + .050);
          const prior = seen.get(stamp);
          if (prior) need(end === prior.end && equal(hand, prior.hand));
          else seen.set(stamp, {end, hand});
        }
        if (s.point !== null) {
          const point = vector(s.point, 3);
          need(ball !== null && close(point.slice(0, 2), center.slice(0, 2)) &&
               -.065 < point[2] - center[2] && point[2] - center[2] < .5);
        }
        i++;
      }
      return i - start;
    }
    function finish(lastRead) {
      const unpaired = samples.length - i;
      if (unpaired) {
        const now = num(samples[i].sampled);
        need(now > lastRead && take(now) === unpaired);
      }
      return unpaired;
    }
    return {take, seen, finish};
  }

  function caps(v, integer) {
    need(vector(v, 6).every((n, k) => integer(v, k) && 0 <= n && n <= 65535));
  }

  function timing(row, prev, active, integer) {
    const now = num(row.sampled), start = num(row.start);
    need(start <= now && (!prev || prev.ack <= start));
    const gap = has(row, "verified_gap"), idle = has(row, "idle_gap");
    if (idle) need(row.idle_gap === true);
    if (!prev) {
      need(!gap && !idle);
      return;
    }
    need(!prev.late);
    const dt = now - prev.sampled, regular = .016 <= dt && dt <= .055;
    if (gap) {
      const g = row.verified_gap;
      need(!idle && Object.keys(g).length === 8);
      const t = num(g.sampled), s = num(g.start), end = num(g.deadline);
      caps(g.output_caps_raw, integer);
      position(g.ref, 6);
      need(prev.ack <= s && s < t && t < end && end <= s + .050000001 &&
           .035 <= t-s && t-s < .050 && .055 < t-prev.sampled && t-prev.sampled <= .075 &&
           .016 <= now-t && now-t <= .040 && t <= start && now <= start+.016 &&
           equal(prev.issued, g.ref) && equal(g.ref, row.ref) && (prev.wrote || prev.retained) &&
           equal(prev.output_caps_raw, g.output_caps_raw) && JOINTS.includes(g.joint) &&
           g.outcome === "verified_outlier" && integer(g, "checks") && g.checks === 3 &&
           !row.temperature_verification);
    } else if (idle) {
      need(!regular && .008 <= dt && dt <= .085 && prev.sampled < active &&
           !prev.wrote && !prev.retained && equal(prev.issued, prev.ref) &&
           equal(prev.ref, row.ref) && !prev.request.some(Boolean));
    } else need(regular);
  }

  function receipt(row, prev, active, hold, limits, integer) {
    const command = vector(row.request, 5);
    need(command.every(x => Math.abs(x) <= .8));
    const target = command.map((x, k) => row.ref[k] + x * STRIDE);
    need(inside(target, limits));
    const sensed = num(row.sensed), chosen = num(row.chosen), before = num(row.before_write);
    need(row.sampled <= sensed && sensed <= chosen && chosen <= before && before <= num(row.ack));
    need(typeof row.late === "boolean" && (!active || row.late || row.ack - row.start <= .050000001));
    const issued = position(row.issued, 6);
    need(inside(issued, limits, ROUNDING) && issued[5] === row.ref[5]);
    need(command.every((x, k) => Math.abs(issued[k] - row.ref[k] - x * STRIDE) <= ROUNDING));
    const changed = !equal(issued, row.ref);
    if (!active || hold) need(!changed && !command.some(Boolean));
    const retained = has(row, "retained") ? row.retained : false;
    need(typeof row.wrote === "boolean" && typeof retained === "boolean");
    need(!(retained && row.wrote) && (!changed || row.wrote) && (row.wrote || retained) === active);
    if (has(row, "verified_gap")) need(retained && !command.some(Boolean));
    if (!active) need(!row.late && !has(row, "output_caps_raw"));
    else {
      caps(row.output_caps_raw, integer);
      if (retained) {
        need(prev && (prev.wrote || prev.retained) && equal(row.ref, prev.issued) &&
             equal(row.output_caps_raw, prev.output_caps_raw));
      }
    }
    return changed;
  }

  // Python round() uses ties to even, including for negative values.
  function counts(value, reference) {
    return [1, 2, 3].map(j => {
      const x = (value[j] - reference[j]) / TICK;
      const a = Math.floor(x), b = x - a;
      return b < .5 || (b === .5 && a % 2 === 0) ? a : a + 1;
    });
  }

  function pathway(reads, origin) {
    const zero = reads[0], sampled = [], positions = [], acknowledged = [], issued = [];
    for (let i = 0; i < reads.length; i++) {
      const row = reads[i], t = row.sampled - origin;
      sampled.push(t);
      positions.push(counts(row.q, zero.q));
      if (i === reads.length - 1) break;
      const ack = row.ack - origin, next = reads[i+1].sampled - origin;
      need(t <= ack && ack <= next && 0 < next - t && next - t < .090);
      acknowledged.push(ack);
      issued.push(counts(row.issued, zero.ref));
    }
    return {sampled, positions, acknowledged, issued};
  }

  function attempt(text, session) {
    const {doc: d, integer} = decode(text);
    need(integer(d, "version") && d.version === 3);
    const summary = d.summary, relay = d.wrist_relay;
    need(summary.demo === false && summary.role === "pan" && d.survey.profile === "desk1" &&
         d.onset.profile === "pause2" && relay.profile === "react1");
    if (has(d, "drive")) need(Array.isArray(d.drive.joints) && equal(d.drive.joints, JOINTS));
    const [bx, by, br] = vector(d.survey.blade, 3);
    need(0 <= bx && bx < 640 && 0 <= by && by < 480 && 45 < br && br < 178);
    const home = vector(d.home, 5);
    need(rows(d.limits).length === 5);
    const limits = d.limits.map((pair, k) => {
      const [lo, hi] = vector(pair, 2), h = home[k];
      need(-TAU <= lo && lo <= h && h <= hi && hi <= TAU && lo < hi);
      return [Math.max(lo, h - TAU / 45), Math.min(hi, h + TAU / 45)];
    });
    const log = rows(d.exchanges);
    need(log.length > 0);
    const origin = num(log[0].sampled);
    const active = d.active === null ? Infinity : num(d.active);
    const synthetic = has(d, "synthetic") ? d.synthetic : false;
    need(typeof synthetic === "boolean" && (session.synthetic === null || session.synthetic === synthetic));
    const start = d.start == null && synthetic ? num(log[0].start) : num(d.start);
    need(session.last < start && start <= num(log[0].start));
    const camera = cameras(d);
    if (d.start != null) need(d.samples.every(f => num(f.stamp) > start));
    const holds = rows(relay.holds), resumes = rows(relay.resumed), uses = rows(relay.uses);
    const subs = rows(has(d, "substitutions") ? d.substitutions : []);
    const reads = [], terminal = d.terminal_feedback;
    const length = log.length + (terminal == null ? 0 : 1);
    let prev = null, started = false, held = false, moved = false, gap = false, late = false;
    let h = 0, r = 0, u = 0, sub = 0, estimated = 0;
    for (let i = 0; i < length; i++) {
      const final = i === log.length, row = final ? terminal : log[i], n = final ? 5 : 6;
      const now = num(row.sampled);
      if (final) {
        const dt = now - prev.sampled;
        need(started && Object.keys(row).length === 3 && !prev.late && .016 <= dt && dt <= .055);
      } else timing(row, prev, active, integer);
      need(inside(position(row.q, n), d.limits, ROUNDING) &&
           inside(position(row.ref, n), limits, ROUNDING));
      if (prev) {
        need(close(prev.issued.slice(0, n), row.ref) && prev.ack <= now);
      } else {
        const target = row.ref.slice(0, 5);
        need(close(home, target) && (!session.reference || close(session.reference, target)));
        if (!session.reference) session.reference = target;
      }

      const batch = camera.take(now);
      if (now === active) {
        need(batch && i >= 2);
        started = true;
      }
      need(started || now < active);
      if (sub < subs.length && subs[sub].sampled === now) {
        const replacement = subs[sub++], axes = rows(replacement.axes);
        need(axes.length && axes.every((k, j) => integer(axes, j) && 0 <= k && k < 5 &&
                                                 (!j || axes[j-1] < k)));
        position(replacement.estimates, axes.length);
        estimated += axes.length;
      }
      if (started) reads.push(row);
      if (final) continue;

      const hold = h < holds.length && holds[h] === now;
      const resumed = r < resumes.length && resumes[r] === now;
      need((!hold && !resumed || started) && resumed === (held && !hold));
      if (u < uses.length && uses[u][0] === now) {
        const stamp = vector(uses[u++], 2)[1];
        need(started && !hold && !resumed && 0 <= now-stamp && now-stamp < .068 && camera.seen.has(stamp));
      }
      if (hold) h++;
      if (resumed) r++;
      const changed = receipt(row, prev, started, hold, limits, integer);
      if (started && changed && i+1 < length) moved = true;
      gap = gap || has(row, "verified_gap");
      late = late || row.late;
      held = hold;
      prev = row;
    }
    const last = terminal == null ? prev.sampled : terminal.sampled;
    const unpaired = camera.finish(last);
    need(h === holds.length && r === resumes.length && u === uses.length && sub === subs.length);
    need(relay.bridges == null || rows(relay.bridges).length === 0);
    for (const [name, n] of [["estimated_axes", estimated], ["wrist_fallback_reads", u]]) {
      if (has(summary, name)) need(integer(summary, name) && summary[name] === n);
    }
    need(integer(summary, "cycles") && summary.cycles === log.length &&
         integer(summary, "captures") && summary.captures === d.samples.length &&
         summary.detected_release === (active !== Infinity) && typeof summary.end === "string");
    session.synthetic = synthetic;
    session.last = Math.max(prev.ack, last, d.samples.length ? d.samples[d.samples.length-1].sampled : -Infinity);

    let reason = null;
    if (!["Optical stream expired", "Time limit"].includes(summary.end) || has(summary, "interval_fault"))
      reason = "interrupted or unknown ending";
    else if (unpaired) reason = "unpaired final camera batch";
    else if (gap) reason = "verified gap";
    else if (subs.length) reason = "encoder substitution";
    else if (late) reason = "late acknowledgment";
    else if (active !== Infinity && !started) reason = "missing activation receipt";
    const interrupted = reason !== null, inactive = active === Infinity;
    if (!reason && inactive) reason = "inactive";
    if (!reason && !moved) reason = "no measured movement interval";
    const path = reason ? null : pathway(reads, origin);
    return {path, interrupted, inactive, reason};
  }

  function review(texts) {
    // Keep even parser and type errors independent of user-provided text.
    try {
      need(Array.isArray(texts) && texts.length > 0 && texts.length <= 32);
      const session = {synthetic: null, reference: null, last: -Infinity};
      const paths = [], offers = [];
      let total = 0, intervals = 0, interrupted = 0, inactive = 0;
      for (let index = 1; index <= texts.length; index++) {
        const text = texts[index-1];
        total += bytes(text);
        need(total <= MAX_BYTES * 2);
        const item = attempt(text, session);
        const count = item.path ? item.path.issued.length : 0;
        if (item.path) paths.push(item.path);
        if (item.interrupted) interrupted++;
        if (item.inactive) inactive++;
        intervals += count;
        offers.push({index, eligible: Boolean(item.path), intervals: count, reason: item.reason});
      }
      return {paths, files: texts.length, eligible: paths.length, skipped: texts.length - paths.length,
              interrupted, inactive, intervals, synthetic: session.synthetic, offers};
    } catch {
      throw new Error("Cannot import this batch. Use complete Ready v3 copies in order from one session.");
    }
  }

  globalThis.readyPath144 = Object.freeze({review});
})();
