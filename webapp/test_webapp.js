// Checks of the web app formulas that do not need the Python package. Run: node webapp/test_webapp.js
"use strict";
require("./fpr.js");
const F = globalThis.FPR, assert = require("assert");
let fails = 0;
function check(name, fn) { try { fn(); console.log("ok   " + name); } catch (e) { fails++; console.log("FAIL " + name + "\n     " + e.message); } }

// Rank-normal scores use p = rank / (N + 1) >= 1 / (N + 1), so p >= 1e-7 covers tables up to ten million rows.
// A nested between-animal table: 4 animals per group, 3 images per animal, 20 cells per image, ICCs 0.2 and 0.1.
function table(seed) {
  const u = F._rng(seed), nrm = () => Math.sqrt(-2 * Math.log(u() || 1e-300)) * Math.cos(2 * Math.PI * u()), rows = [];
  ["ctl", "trt"].forEach(g => { for (let a = 0; a < 4; a++) { const ua = Math.sqrt(0.2) * nrm();
    for (let s = 0; s < 3; s++) { const us = Math.sqrt(0.1) * nrm(); for (let c = 0; c < 20; c++) rows.push({ y: ua + us + Math.sqrt(0.7) * nrm(), g, u: g + a, s: "s" + s }); } } });
  return rows;
}

check("qnorm inverts the normal distribution function for p >= 1e-7 (relative error < 1e-10)", () => {
  const Q = F._, worst = [1e-7, 1e-6, 1e-4, 0.01, 0.02425, 0.1, 0.3, 0.5, 0.7, 0.97575, 0.999, 1 - 1e-8]
    .map(p => { const x = F._qnorm(p); return Math.abs(p < 0.5 ? 0.5 * Q.erfc(-x / Math.SQRT2) - p : (1 - p) - 0.5 * Q.erfc(x / Math.SQRT2)) / Math.min(p, 1 - p); }).reduce((a, b) => Math.max(a, b));
  assert(worst < 1e-10, "largest relative error " + worst);
});

check("rank-normal scores: van der Waerden values, average ranks for ties", () => {
  const z = F._rankNormal([3, 1, 2, 2]);   // ranks 4, 1, 2.5, 2.5 of N = 4
  [4, 1, 2.5, 2.5].forEach((r, i) => assert(Math.abs(z[i] - F._qnorm(r / 5)) < 1e-15, "row " + i));
});

check("Mann-Whitney prediction is identical before and after y -> exp(2y)", () => {
  const rows = table(11), tr = rows.map(r => Object.assign({}, r, { y: Math.exp(2 * r.y) }));
  const a = F.predictTable(F.analyse(rows, true), { B: 200, seed: 3 }), b = F.predictTable(F.analyse(tr, true), { B: 200, seed: 3 });
  ["fpr", "lo", "hi"].forEach(k => assert.strictEqual(a.mw[k], b.mw[k], "mw." + k + ": " + a.mw[k] + " vs " + b.mw[k]));
  const ta = F.mwTest(...["ctl", "trt"].map(g => rows.filter(r => r.g === g).map(r => r.y))),
    tb = F.mwTest(...["ctl", "trt"].map(g => tr.filter(r => r.g === g).map(r => r.y)));
  assert.strictEqual(ta.p, tb.p, "the test itself");
  // the t-test on rows is not rank based, so its prediction should move: this shows the check can fail
  assert(Math.abs(a.row.fpr - b.row.fpr) > 0.01, "row t-test unchanged; the check would not detect a scale effect");
  console.log("     MW " + (100 * a.mw.fpr).toFixed(1) + "% (90%: " + (100 * a.mw.lo).toFixed(1) + "-" + (100 * a.mw.hi).toFixed(1) +
    "); t-test on rows " + (100 * a.row.fpr).toFixed(1) + "% -> " + (100 * b.row.fpr).toFixed(1) + "% after exp(2y)");
});

check("Mann-Whitney on normal data: rank-scale shares close to the analysis-scale shares", () => {
  const Y = F.analyse(table(5), true), p = F.predictTable(Y, { B: 50, seed: 1 });
  assert(Math.abs(p._estRank.vu - p._est.vu) < 0.05, "animal share " + p._estRank.vu + " vs " + p._est.vu);
});

check("exact routine for unbalanced designs equals the closed form on balanced designs (< 0.001 points)", () => {
  [[4, 3, 20, 0.2, 0.1], [3, 5, 8, 0.05, 0.3], [8, 2, 50, 0.4, 0.02], [5, 1, 30, 0.1, 0]].forEach(([n, f, m, vu, vs]) => {
    const rows = []; ["A", "B"].forEach(g => { for (let a = 0; a < n; a++) for (let s = 0; s < f; s++) for (let c = 0; c < m; c++) rows.push({ y: 0, g, u: g + a, s: "s" + s }); });
    const S = F._prepBetween(F.analyse(rows, true)), bal = Object.fromEntries(F.gaussian({ layout: "between", n, f, m, vu, vs }, 0.05));
    ["row", "field"].forEach(k => { const e = F._exactRate(S, k, vu, vs, 0.05); assert(Math.abs(e - bal[k]) < 1e-5, `${n}/${f}/${m} ${k}: ${e} vs ${bal[k]}`); });
    assert(Math.abs(F._mwExact(S, vu, vs, 0.05) - F.mannWhitney({ n, f, m, vu, vs }, 0.05)) < 1e-9, "Mann-Whitney");
  });
});

check("unbalanced table: predictions equal hierscope.fpr.predict_error_rates (Python) to < 0.001 points", () => {
  const fx = require("./test_unbalanced.json"), P = F.predictTable(F.analyse(fx.rows, true), { B: 20, seed: 1 });
  assert(P._exact, "the exact routine was not used");
  Object.entries(fx.python_fpr).forEach(([k, v]) => assert(Math.abs(P[k].fpr - v) < 1e-5, `${k}: web ${P[k].fpr} vs Python ${v}`));
  console.log("     " + Object.entries(fx.python_fpr).map(([k, v]) => `${k} ${(100 * P[k].fpr).toFixed(3)}% (Python ${(100 * v).toFixed(3)}%)`).join(", "));
});

check("Mann-Whitney prediction is not given for tied values (0/1 outcome), with a note; given for distinct values", () => {
  const rows = [], rows2 = []; let k = 0;
  ["A", "B"].forEach(g => { for (let a = 0; a < 5; a++) for (let s = 0; s < 3; s++) for (let c = 0; c < 6; c++) {
    k++; rows.push({ y: (k * 7919) % 3 === 0 ? 1 : 0, g, u: g + a, s: g + a + "s" + s });
    rows2.push({ y: Math.sin(k) + 0.01 * a, g, u: g + a, s: g + a + "s" + s }); } });
  const P = F.predictTable(F.analyse(rows, true), { B: 20, seed: 1 }), Q = F.predictTable(F.analyse(rows2, true), { B: 20, seed: 1 });
  assert(!("mw" in P) && /tied/.test(P._mwNote || ""), "binary: mw " + JSON.stringify(P.mw) + ", note " + P._mwNote);
  assert("mw" in Q && isFinite(Q.mw.fpr) && Q._mwNote === null, "distinct values: no Mann-Whitney prediction");
});

check("scope flags match Python recommendation boundaries", () => {
  const S = F.recommendationScope;
  assert.strictEqual(S("continuous", false, 4, 2, false).status, "validated");
  assert.strictEqual(S("continuous", false, 4, 3, false).status, "outside validated scope");
  [["binary", false, 4], ["count", false, 9], ["count", false, 10], ["count", false, 11], ["count", true, 12]].forEach(([k,w,n]) => {
    assert.strictEqual(S(k,w,n,2,false).status,"extrapolated");
    assert(S(k,w,n,2,false).reasons.length);
  });
  assert.strictEqual(S("count", false, 4, 2, true).status, "extrapolated");
});
check("0/1 outcomes: wording follows the designs of the calibration study", () => {
  const r = (w, n) => F.recommendationScope("binary", w, n, 2, false).reasons.join();
  [3, 8, 11].forEach(n => assert(/checked only in the calibration study/.test(r(false, n))));
  [[false, 2], [false, 12], [true, 4]].forEach(([w, n]) => assert(/not calibrated by simulation/.test(r(w, n))));
});
check("offset data compare row rates averaged within images then animals", () => {
  const rows = [], counts = [];
  ["A", "B"].forEach((g, gi) => { for (let u=0;u<4;u++) for(let s=0;s<2;s++) for(let r=0;r<3;r++) {
    const exposure=gi?10:1, count=(8+u+r+s)*exposure;
    rows.push({g,u:g+u,s:"s"+s,y:F.exposureRate(count,exposure)});
    counts.push({g,u:g+u,s:"s"+s,y:count});
  }});
  assert(Math.abs(F.analyse(rows,true).tests.unit.p-1)<1e-10);
  assert(F.analyse(counts,true).tests.unit.p<.001);
  [0,-1,NaN,Infinity].forEach(e => assert.throws(() => F.exposureRate(1,e), /Exposure/));
});
check("verdicts express model-based predictions without certifying validity", () => {
  assert.strictEqual(F.verdict(.065)[1], "predicted rate <= 6.5% (model-based)");
  assert(/> 6.5%/.test(F.verdict(.066)[1]));
  assert(/> 10%/.test(F.verdict(.11)[1]));
});

check("primary policy agrees with Python for few paired units and count boundaries", () => {
  assert(F.unitPrimary("continuous",true,3,false));
  assert(!F.unitPrimary("continuous",true,4,false));
  assert(F.unitPrimary("count",false,8,false));
  assert(!F.unitPrimary("count",false,9,false));
  assert(F.unitPrimary("count",false,30,true));
});

// Exact reference in integers (hundredths), for tables shifted or scaled by any amount.
check("permutation and sign-flip p-values equal an integer enumeration on any scale", () => {
  const u = F._rng(7), int = (lo, hi) => lo + Math.floor(u() * (hi - lo)), abs = Math.abs;
  const flips = k => { let o = null, c = 0; const M = 1 << k.length; for (let i = 0; i < M; i++) { const s = abs(k.reduce((t, v, j) => t + (i >> j & 1 ? -v : v), 0)); if (o === null) o = s; if (s >= o) c++; } return c / M; };
  const perms = (k, n) => { const N = k.length, T = k.reduce((a, b) => a + b, 0); let o = null, c = 0, m = 0;
    (function rec(i, left, s) { if (!left) { const d = abs(s * N - T * n); if (o === null) o = d; m++; if (d >= o) c++; return; } if (N - i < left) return; rec(i + 1, left - 1, s + k[i]); rec(i + 1, left, s); })(0, n, 0); return c / m; };
  [[0, 1], [1e3, 1], [1e5, 1], [1e6, 1], [0, 1e-14], [0, 1e9]].forEach(([base, scale]) => { for (let r = 0; r < 40; r++) {
    const k = Array.from({ length: 8 }, () => int(0, 60)), d = Array.from({ length: 6 }, () => int(-30, 60)), y = v => base + scale * v / 100;
    const p = F.analyse(k.map((v, i) => ({ y: y(v), g: i < 4 ? "A" : "B", u: "u" + i, s: "" })), false).perm.p;
    assert(abs(p - perms(k, 4)) < 1e-12, `between, base ${base}, scale ${scale}: ${p} vs ${perms(k, 4)}`);
    const q = F.analyse(d.flatMap((v, i) => [{ y: y(0), g: "A", u: "u" + i, s: "" }, { y: y(v), g: "B", u: "u" + i, s: "" }]), false).perm.p;
    assert(abs(q - flips(d)) < 1e-12, `within, base ${base}, scale ${scale}: ${q} vs ${flips(d)}`);
  } });
});

check("large values do not hide differences between rearrangements", () => {
  const t = (g, y, u) => y.map((v, i) => ({ y: v, g: g[i], u: "u" + (u ? u[i] : i), s: "" })), p = r => F.analyse(r, false).perm.p;
  assert(Math.abs(p(t("AAAABBBB", [0, 1, 2, 3, 4, 5, 6, 1e9])) - 2 / 70) < 1e-12);
  const pairs = t("AAAAAABBBBBB", [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]);
  assert.strictEqual(p(pairs), 2 / 64);
  assert.strictEqual(p(pairs.concat({ y: 1e14, g: "A", u: "u6", s: "" })), 2 / 64);
});

if (fails) { console.log(fails + " check(s) failed"); process.exit(1); } else console.log("all checks passed");
