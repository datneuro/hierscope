/* Predicted false-positive rate of analyses of nested data. Same formulas as hierscope.fpr (Python): balanced designs in
   closed form; tables whose groups vary between units with their actual numbers (exactRate, v4).
   All computation is local; nothing is sent anywhere. */
(function (root) {
  "use strict";
  var LG = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  function lgamma(x) {
    var y = x, t = x + 5.5, s = 1.000000000190015;
    t -= (x + 0.5) * Math.log(t);
    for (var j = 0; j < 6; j++) s += LG[j] / ++y;
    return -t + Math.log(2.5066282746310005 * s / x);
  }
  function betacf(a, b, x) {
    var tiny = 1e-300, c = 1, d = 1 - (a + b) * x / (a + 1);
    if (Math.abs(d) < tiny) d = tiny;
    d = 1 / d;
    var h = d;
    for (var m = 1; m <= 500; m++) {
      var m2 = 2 * m, aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < tiny) d = tiny;
      c = 1 + aa / c; if (Math.abs(c) < tiny) c = tiny;
      d = 1 / d; h *= d * c;
      aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1));
      d = 1 + aa * d; if (Math.abs(d) < tiny) d = tiny;
      c = 1 + aa / c; if (Math.abs(c) < tiny) c = tiny;
      d = 1 / d;
      var del = d * c;
      h *= del;
      if (Math.abs(del - 1) < 1e-14) break;
    }
    return h;
  }
  function ibeta(a, b, x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    var bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    return x < (a + 1) / (a + b + 2) ? bt * betacf(a, b, x) / a : 1 - bt * betacf(b, a, 1 - x) / b;
  }
  function tTwoSided(t, df) { return ibeta(df / 2, 0.5, df / (df + t * t)); }
  function bisect(f, lo, hi) {
    for (var i = 0; i < 200; i++) { var mid = (lo + hi) / 2; if (f(mid) > 0) lo = mid; else hi = mid; }
    return (lo + hi) / 2;
  }
  function tCrit(df, alpha) { return bisect(function (t) { return tTwoSided(t, df) - alpha; }, 0, 1e4); }
  function normTwoSided(z) { return erfc(Math.abs(z) / Math.SQRT2); }
  function gammp(a, x) {
    if (x <= 0) return 0;
    if (x < a + 1) {
      var ap = a, sum = 1 / a, del = sum;
      for (var n = 0; n < 2000; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-15) break; }
      return sum * Math.exp(-x + a * Math.log(x) - lgamma(a));
    }
    var b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (var i = 1; i < 2000; i++) {
      var an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; var dl = d * c; h *= dl;
      if (Math.abs(dl - 1) < 1e-15) break;
    }
    return 1 - Math.exp(-x + a * Math.log(x) - lgamma(a)) * h;
  }
  function erfc(x) { return x < 0 ? 2 - erfc(-x) : 1 - gammp(0.5, x * x); }
  function chi2Inv(p, df) { return bisect(function (x) { return p - gammp(df / 2, x / 2); }, 0, df + 40 * Math.sqrt(2 * df) + 60); }

  /* P(sum lambda_i chi2(df_i) > 0), Imhof 1961 */
  function imhof(lam, df, nGrid) {
    var mx = Math.max.apply(null, lam.map(Math.abs)), L = [], D = [];
    lam.forEach(function (l, i) { if (Math.abs(l) > 1e-12 * mx && df[i] > 0) { L.push(l / mx); D.push(df[i]); } });
    if (L.every(function (l) { return l <= 0; })) return 0;
    if (L.every(function (l) { return l >= 0; })) return 1;
    function f(w) {
      var u = w / (1 - w), th = 0, lr = 0, i;
      if (u === 0) { th = 0; for (i = 0; i < L.length; i++) th += D[i] * L[i]; return 0.5 * th; }
      for (i = 0; i < L.length; i++) { var lu = L[i] * u; th += D[i] * Math.atan(lu); lr += D[i] * Math.log1p(lu * lu); }
      return Math.sin(0.5 * th) / u * Math.exp(-0.25 * lr) / ((1 - w) * (1 - w));
    }
    /* composite Simpson on a grid refined near w = 0, where the integrand is concentrated when df are large */
    var N = nGrid ? 2 * Math.ceil(nGrid / 2) : 60000, s = 0;
    function g(v) { var w = v * v * v; return f(w) * 3 * v * v; }
    var b = Math.cbrt(1 - 1e-7), h = b / N;
    for (var k = 0; k <= N; k++) s += (k === 0 || k === N ? 1 : k % 2 ? 4 : 2) * g(k * h);
    return Math.min(1, Math.max(0, 0.5 + s * h / 3 / Math.PI));
  }
  function ems(L0, terms, alpha, nGrid) {
    var t = terms.filter(function (x) { return x[1] > 0; }), nu = t.reduce(function (a, x) { return a + x[1]; }, 0);
    var tc = tCrit(nu, alpha);
    return imhof([L0].concat(t.map(function (x) { return -tc * tc * x[0] / nu; })), [1].concat(t.map(function (x) { return x[1]; })), nGrid);
  }
  /* d: {layout:'between'|'within', n, f, m, vu, vs, vug}; total variance 1. nGrid: optional Simpson grid (default 60000) */
  function gaussian(d, alpha, nGrid) {
    var ve = 1 - d.vu - d.vs - (d.layout === "within" ? d.vug : 0), n = d.n, f = d.f, m = d.m, F = ve + m * d.vs, out = [];
    if (d.layout === "between") {
      var L = F + m * f * d.vu;
      out.push(["row", ems(L, [[L, 2 * n - 2], [F, 2 * n * (f - 1)], [ve, 2 * n * f * (m - 1)]], alpha, nGrid)]);
      out.push(["field", ems(L, [[L, 2 * n - 2], [F, 2 * n * (f - 1)]], alpha, nGrid)]);
      out.push(["unit", alpha]);
    } else {
      var W = F + m * f * d.vug, U = W + 2 * m * f * d.vu;
      out.push(["row", ems(W, [[U, n - 1], [W, n - 1], [F, 2 * n * (f - 1)], [ve, 2 * n * f * (m - 1)]], alpha, nGrid)]);
      out.push(["field", ems(W, [[U, n - 1], [W, n - 1], [F, 2 * n * (f - 1)]], alpha, nGrid)]);
      out.push(["lmm", ems(W, [[W, n - 1], [F, 2 * n * (f - 1)]], alpha, nGrid)]);
      out.push(["paired", alpha]);
    }
    return out;
  }
  /* counts between units: {n, f, mean, su, sf} */
  function counts(d, alpha) {
    var e = Math.exp((d.su * d.su + d.sf * d.sf) / 2) / d.mean, tau = d.su * d.su + (d.sf * d.sf + e) / d.f, nu = 2 * d.n - 2, N = 2 * d.n;
    var z = bisect(function (x) { return normTwoSided(x) - alpha; }, 0, 40), t = tCrit(nu, alpha);
    function rate(c, phi) {
      var K = 400, s = 0;
      for (var k = 0; k < K; k++) s += normTwoSided(c * Math.sqrt(Math.max(chi2Inv((k + 0.5) / K, nu) / N, phi)));
      return s / K;
    }
    var p1 = e / d.f / tau, p2 = (d.sf * d.sf + e) / d.f / tau;
    return [["w1", rate(z, p1)], ["w2", rate(z, p2)], ["b1", rate(t, p1)], ["b2", rate(t, p2)], ["unit", alpha]];
  }
  function zFromP(p) { return bisect(function (x) { return normTwoSided(x) - p; }, 0, 40); }
  root.FPR = { gaussian: gaussian, counts: counts, tCrit: tCrit, imhof: imhof, _: { tCrit: tCrit, tTwo: tTwoSided, chi2Inv: chi2Inv, erfc: erfc, zFromP: zFromP } };
})(typeof window !== "undefined" ? window : globalThis);
/* ---- additions: power, descriptive audit, unit-level tests, recalibrated p-values ---- */
(function (root) {
  "use strict";
  var Q = root.FPR._;
  function mean(a) { var m = a.reduce(function (x, y) { return x + y; }, 0) / a.length; return m + a.reduce(function (s, x) { return s + (x - m); }, 0) / a.length; } /* second pass: removes the rounding error of long sums */
  function vari(a) { var m = mean(a); return a.reduce(function (s, x) { return s + (x - m) * (x - m); }, 0) / (a.length - 1); }
  /* two-sided power of a t-test with noncentrality d and df degrees of freedom */
  function power(d, df, alpha) {
    var tc = Q.tCrit(df, alpha), K = 600, s = 0;
    for (var k = 0; k < K; k++) {
      var c = tc * Math.sqrt(Q.chi2Inv((k + 0.5) / K, df) / df);
      s += 0.5 * Q.erfc((c - d) / Math.SQRT2) + 0.5 * Q.erfc((c + d) / Math.SQRT2);
    }
    return s / K;
  }
  function unitVar(d) { var ve = 1 - d.vu - d.vs - (d.layout === "within" ? d.vug : 0); return d.layout === "within" ? 2 * (d.vug + d.vs / d.f + ve / (d.f * d.m)) : 2 * (d.vu + d.vs / d.f + ve / (d.f * d.m)); }
  function powerUnit(d, effect, alpha) { var df = d.layout === "within" ? d.n - 1 : 2 * d.n - 2; return df < 1 ? 0 : power(effect / Math.sqrt(unitVar(d) / d.n), df, alpha); }
  function needN(d, effect, target, alpha) {
    for (var n = 2; n <= 500; n++) { var e = Object.assign({}, d, { n: n }); if (powerUnit(e, effect, alpha) >= target) return n; }
    return null;
  }
  function welch(a, b) {
    var va = vari(a) / a.length, vb = vari(b) / b.length, df = (va + vb) * (va + vb) / (va * va / (a.length - 1) + vb * vb / (b.length - 1));
    var d = mean(b) - mean(a), se = Math.sqrt(va + vb), t = d / se, tc = Q.tCrit(df, 0.05);
    return { diff: d, se: se, t: t, df: df, p: Q.tTwo(Math.abs(t), df), lo: d - tc * se, hi: d + tc * se, n: [a.length, b.length] };
  }
  function pairedT(x) { var m = mean(x), se = Math.sqrt(vari(x) / x.length), df = x.length - 1, tc = Q.tCrit(df, 0.05); return { diff: m, se: se, t: m / se, df: df, p: Q.tTwo(Math.abs(m / se), df), lo: m - tc * se, hi: m + tc * se, n: [x.length] }; }
  function groupBy(rows, key) { var o = new Map(); rows.forEach(function (r) { var k = key(r); if (!o.has(k)) o.set(k, []); o.get(k).push(r); }); return o; }
  /* means of images, then of units in each group; e: largest size of the rounding error of a value of the unit */
  function average(rows, fkey) {
    var fields = [], cells = [];
    groupBy(rows, fkey).forEach(function (v) { fields.push({ u: v[0].u, g: v[0].g, m: mean(v.map(function (r) { return r.y; })), n: v.length, v: v }); });
    groupBy(fields, function (f) { return f.u + "\u0001" + f.g; }).forEach(function (v) { cells.push({ u: v[0].u, g: v[0].g, m: mean(v.map(function (f) { return f.m; })), k: v.length, n: v.reduce(function (s, f) { return s + f.n; }, 0),
      e: v.reduce(function (m, f) { return f.v.reduce(function (q, r) { return Math.max(q, r.e === undefined ? Math.abs(r.y) : r.e); }, m); }, 0) }); });
    return { fields: fields, cells: cells };
  }
  /* Rows for the permutation test. Whole numbers (not transformed) are stored exactly, and a level common to both groups, or
     to both conditions of a unit, cancels in every rearrangement. It is subtracted first: the rounding error then follows
     the differences, not the level. As _compared_means in hierscope.stats.engines. */
  function centred(rows, within) {
    if (!rows.every(function (r) { return Number.isSafeInteger(r.y) && (r.e === undefined || r.e === Math.abs(r.y)); })) return rows;
    var first = new Map(), mid = rows.map(function (r) { return r.y; }).sort(function (a, b) { return a - b; })[rows.length >> 1];
    rows.forEach(function (r) { if (!first.has(r.u)) first.set(r.u, r.y); });
    return rows.map(function (r) { return { y: r.y - (within ? first.get(r.u) : mid), g: r.g, u: r.u, s: r.s }; });
  }
  /* rows: {y, g, u, s, e}; e: size of the rounding error of y in units of its precision (default |y|); returns layout, unit table, nested ANOVA components and tests */
  function analyse(rows, hasField) {
    var gs = Array.from(new Set(rows.map(function (r) { return r.g; }))).sort(), units = groupBy(rows, function (r) { return r.u; });
    var within = false, between = false;
    units.forEach(function (v) { if (new Set(v.map(function (r) { return r.g; })).size > 1) within = true; else between = true; });
    var fkey = function (r) { return hasField ? r.u + "\u0001" + r.g + "\u0001" + r.s : r.u + "\u0001" + r.g; };
    var N = rows.length, avg = average(rows, fkey), fields = avg.fields, cells = avg.cells, pc = average(centred(rows, within), fkey).cells;
    var Y = { layout: within ? "within" : "between", mixed: within && between, groups: gs, fields: fields, cells: cells, N: N, nUnits: units.size, nFields: fields.length };
    /* components: unweighted-means nested ANOVA on cells, fields and rows, group means removed */
    var sse = 0, dfe = 0, ssf = 0, dff = 0;
    fields.forEach(function (f) { f.v.forEach(function (r) { sse += (r.y - f.m) * (r.y - f.m); }); dfe += f.n - 1; });
    groupBy(fields, function (f) { return f.u + "\u0001" + f.g; }).forEach(function (v) { var m = mean(v.map(function (f) { return f.m; })); v.forEach(function (f) { ssf += (f.m - m) * (f.m - m); }); dff += v.length - 1; });
    var mh = 1 / mean(fields.map(function (f) { return 1 / f.n; })), kh = 1 / mean(cells.map(function (c) { return 1 / c.k; }));
    var ve = dfe ? sse / dfe : 0, msf = dff ? ssf / dff : null, vs = msf === null ? 0 : Math.max(msf - ve / mh, 0), v1 = msf === null ? ve / mh : Math.max(msf, vs + ve / mh);
    var vu, vug = 0;
    if (Y.layout === "between") {
      var ss = 0, df = 0; gs.forEach(function (g) { var a = cells.filter(function (c) { return c.g === g; }).map(function (c) { return c.m; }); if (a.length > 1) { ss += vari(a) * (a.length - 1); df += a.length - 1; } });
      vu = Math.max(ss / df - v1 / kh, 0); Y.dfu = df;
    } else {
      var d = [], s2 = [], dp = [], de = []; units.forEach(function (_, u) { var a = cells.filter(function (c) { return c.u === u; }); if (a.length === 2) { var A = a.find(function (c) { return c.g === gs[0]; }), B = a.find(function (c) { return c.g === gs[1]; }); d.push(B.m - A.m); var pA = pc[cells.indexOf(A)], pB = pc[cells.indexOf(B)]; dp.push(pB.m - pA.m); de.push(pA.e + pB.e); s2.push((A.m + B.m) / 2); } });
      var vd = d.length > 1 ? vari(d) : 0; vug = Math.max(vd / 2 - v1 / kh, 0); vu = s2.length > 1 ? Math.max(vari(s2) - vd / 4, 0) : 0; Y.diffs = d; Y.avgs = s2;
    }
    Y.ss = { sse: sse, dfe: dfe, ssf: ssf, dff: dff }; Y.hasField = !!hasField;
    var tot = vu + vug + vs + ve || 1; Y.vc = { vu: vu, vug: vug, vs: vs, ve: ve, total: tot, icc: vu / tot, iccf: vs / tot, icug: vug / tot }; Y.kh = kh; Y.mh = mh;
    Y.tests = {};
    if (gs.length === 2) {
      var pick = function (arr, g, f) { return arr.filter(function (x) { return x.g === g; }).map(f); };
      var A = pick(rows, gs[0], function (r) { return r.y; }), B = pick(rows, gs[1], function (r) { return r.y; });
      if (N > cells.length && A.length > 1 && B.length > 1) Y.tests.row = welch(A, B);
      if (hasField && fields.length > cells.length) Y.tests.field = welch(pick(fields, gs[0], function (f) { return f.m; }), pick(fields, gs[1], function (f) { return f.m; }));
      if (Y.layout === "between") { var a = pick(cells, gs[0], function (c) { return c.m; }), b = pick(cells, gs[1], function (c) { return c.m; }); if (a.length > 1 && b.length > 1) { Y.tests.unit = welch(a, b); var pm = function (c) { return c.m; }, pe = function (c) { return c.e; }; Y.perm = perm(pick(pc, gs[0], pm), pick(pc, gs[1], pm), pick(pc, gs[0], pe), pick(pc, gs[1], pe)); } }
      else if (Y.diffs.length > 1) { Y.tests.unit = pairedT(Y.diffs); Y.perm = signflip(dp, de); }
    }
    return Y;
  }
  function choose(n, k) { var r = 1; for (var i = 1; i <= k; i++) r = r * (n - k + i) / i; return Math.round(r); }
  /* Whether |sum C y| >= |sum c y| for integer coefficients C and c, ties included, as in hierscope.stats.permutation_test:
     |T| >= |t| is the same as (T - t)(T + t) >= 0, and units with the same coefficient cancel before anything is added.
     A factor is zero within the rounding error of the units that remain in it (e: size of their values). */
  function asExtreme(C, c, y, e) {
    var k = (8 + y.length) * 2.220446049250313e-16, sign = function (q) {
      var d = 0, s = 0; for (var i = 0; i < y.length; i++) { var w = C[i] + q * c[i]; d += w * y[i]; s += Math.abs(w) * e[i]; }
      return Math.abs(d) <= k * s ? 0 : d > 0 ? 1 : -1; };
    return sign(-1) * sign(1) >= 0;
  }
  function perm(a, b, ea, eb) {
    var y = a.concat(b), e = ea.concat(eb), n = a.length, N = y.length, tot = choose(N, n); if (tot > 20000) return null;
    var C = y.map(function () { return -n; }), obs = y.map(function (_, i) { return i < n ? N - n : -n; }), c = 0, k = 0;
    (function rec(i, left) { if (left === 0) { k++; if (asExtreme(C, obs, y, e)) c++; return; } if (N - i < left) return; C[i] = N - n; rec(i + 1, left - 1); C[i] = -n; rec(i + 1, left); })(0, n);
    return { p: c / k, min: (a.length === b.length ? 2 : 1) / tot };
  }
  function signflip(d, e) {
    var n = d.length; if (n > 15) return null;
    var c = 0, M = 1 << n, one = d.map(function () { return 1; });
    for (var i = 0; i < M; i++) if (asExtreme(one.map(function (_, j) { return i >> j & 1 ? -1 : 1; }), one, d, e)) c++;
    return { p: c / M, min: 2 / M };
  }
  /* p-value that a reported statistic would have had with the correct reference (balanced design) */
  function recal(kind, p, d) {
    if (kind === "wald") { var nu = 2 * d.n - 2, z = Q.zFromP(p); return Q.tTwo(z * Math.sqrt(nu / (2 * d.n)), nu); }
    var ve = 1 - d.vu - d.vs, F = ve + d.m * d.vs, L = F + d.m * d.f * d.vu, t = [[L, 2 * d.n - 2], [F, 2 * d.n * (d.f - 1)]];
    if (kind === "row") t.push([ve, 2 * d.n * d.f * (d.m - 1)]);
    t = t.filter(function (x) { return x[1] > 0; }); var df = t.reduce(function (a, x) { return a + x[1]; }, 0), tc = Q.tCrit(df, p);
    return root.FPR.imhof([L].concat(t.map(function (x) { return -tc * tc * x[0] / df; })), [1].concat(t.map(function (x) { return x[1]; })));
  }
  Object.assign(root.FPR, { power: power, powerUnit: powerUnit, needN: needN, analyse: analyse, recal: recal });
})(typeof window !== "undefined" ? window : globalThis);
/* ---- v3 additions (2 December 2026): Mann-Whitney on rows, prediction intervals from generalized pivotal quantities,
   rank test. Same formulas as hierscope.fpr (Python); validation in benchmarks/fpr_validation. ---- */
(function (root) {
  "use strict";
  var Q = root.FPR._;
  function mean(a) { return a.reduce(function (x, y) { return x + y; }, 0) / a.length; }
  function ssq(a) { var m = mean(a); return a.reduce(function (s, x) { return s + (x - m) * (x - m); }, 0); }
  /* Mann-Whitney test on all rows, groups between units, balanced: n units per group, f images per unit, m rows per image.
     Variance of U under the nested normal model from the arcsine formula; the test is referred to the normal distribution. */
  function mannWhitney(d, alpha) {
    var r = d.n * d.f * d.m, iu = d.vu, is = d.vs, cl = [[1 / r, 1], [(d.m - 1) / r, iu + is], [(d.f - 1) * d.m / r, iu], [(d.n - 1) * d.f * d.m / r, 0]], V = 0;
    cl.forEach(function (a) { cl.forEach(function (b) { V += a[0] * b[0] * Math.asin(Math.min((a[1] + b[1]) / 2, 1)) / (2 * Math.PI); }); });
    var W = ((2 * r + 1) / (12 * r * r)) / V, z = Q.zFromP(alpha === undefined ? 0.05 : alpha);
    return Q.erfc(z * Math.sqrt(W) / Math.SQRT2);
  }
  /* seeded random numbers (mulberry32), normal and chi-square draws (Marsaglia and Tsang) */
  function rng(seed) { var a = seed >>> 0; return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function normal(u) { var x = u(), y = u(); return Math.sqrt(-2 * Math.log(x || 1e-300)) * Math.cos(2 * Math.PI * y); }
  function gamma(k, u) {
    if (k < 1) return gamma(k + 1, u) * Math.pow(u() || 1e-300, 1 / k);
    var d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) { var x = normal(u), v = 1 + c * x; if (v <= 0) continue; v = v * v * v; var w = u(); if (w < 1 - 0.0331 * x * x * x * x || Math.log(w) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v; }
  }
  function chi2(df, u) { return 2 * gamma(df / 2, u); }
  /* variance components of an analysed table, point estimate ("est") or generalized pivotal draw, as hierscope.fpr._draws */
  function components(Y, draw) {
    var S = Y.ss, c = draw ? function (df) { return chi2(df, draw); } : function (df) { return df; };
    var ve = S.dfe ? S.sse / c(S.dfe) : 0, vs = S.dff ? Math.max(S.ssf / c(S.dff) - ve / Y.mh, 0) : 0, q = (vs + ve / Y.mh) / Y.kh, vu, vug = 0;
    if (Y.layout === "between") {
      var ss = 0, k = 0; Y.groups.forEach(function (g) { var a = Y.cells.filter(function (x) { return x.g === g; }).map(function (x) { return x.m; }); if (a.length > 1) { ss += ssq(a); k += a.length - 1; } });
      vu = k ? Math.max(ss / c(k) - q, 0) : 0;
    } else {
      var kk = Y.diffs.length - 1; if (kk < 1) return null;
      vug = Math.max(ssq(Y.diffs) / c(kk) / 2 - q, 0); vu = Math.max(ssq(Y.avgs) / c(kk) - (vug + q) / 2, 0);
    }
    var tot = vu + vug + vs + ve; if (!(tot > 0)) return null;
    return { vu: vu / tot, vug: vug / tot, vs: vs / tot };
  }
  /* inverse standard normal distribution function (Acklam's rational approximation, one Halley step) */
  function qnorm(p) {
    var a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239],
      b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572],
      c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
      d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416], q, r, x;
    if (p < 0.02425) { q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p > 1 - 0.02425) { q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else { q = p - 0.5; r = q * q; x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    var e = 0.5 * Q.erfc(-x / Math.SQRT2) - p, u = e * Math.sqrt(2 * Math.PI) * Math.exp(x * x / 2);
    return x - u / (1 + x * u / 2);
  }
  /* rank-normal (van der Waerden) scores of all rows pooled: z = qnorm(rank / (N + 1)), average ranks for ties.
     Scores depend on the order of the values only, so any strictly increasing transformation leaves them unchanged. */
  function rankNormal(ys) {
    var N = ys.length, o = ys.map(function (v, i) { return i; }).sort(function (i, j) { return ys[i] - ys[j]; }), z = new Array(N);
    for (var i = 0; i < N;) { var j = i; while (j + 1 < N && ys[o[j + 1]] === ys[o[i]]) j++; var s = qnorm(((i + j) / 2 + 1) / (N + 1)); for (var k = i; k <= j; k++) z[o[k]] = s; i = j + 1; }
    return z;
  }
  /* the analysed table with each row value replaced by its rank-normal score; used for the Mann-Whitney prediction,
     whose intraclass correlations are on the latent normal scale (supplement S23) */
  function rankTable(Y) {
    var rows = []; Y.fields.forEach(function (f) { f.v.forEach(function (r) { rows.push(r); }); });
    var z = rankNormal(rows.map(function (r) { return r.y; }));
    return root.FPR.analyse(rows.map(function (r, i) { return { y: z[i], g: r.g, u: r.u, s: r.s }; }), Y.hasField);
  }
  /* ---- v4 (4 December 2026): exact predictions for the actual (unbalanced) design when the groups vary between units,
     as hierscope.fpr.fpr_ttest and fpr_mann_whitney. Under the null a Welch t-test rejects when (a'y)^2 > t^2 y'Qy, i.e. when
     sum lambda_i chi2_1 > 0 over the eigenvalues of (aa' - t^2 Q) V. Q is positive semi-definite, so exactly one eigenvalue, lp, is
     positive, and with W = sum |lambda_j| chi2 of the others, the rate is P(lp Z^2 > W) = (2/pi) int_0^{pi/2} E exp(-W / (2 lp sin^2 th)) dth
     (Craig's formula), whose integrand prod_j (1 + s |lambda_j|)^(-df_j/2), s = 1 / (lp sin^2 th), is smooth and does not oscillate.
     The product is det(I - s (aa' - t^2 Q) V) / (1 - s lp); aa' - t^2 Q is diagonal plus rank 2 and V diagonal plus one rank-one term
     per unit, so the determinant follows from the matrix determinant lemma in O(number of fields), without forming any matrix. ---- */
  function prepBetween(Y) {
    var gi = {}; Y.groups.forEach(function (g, i) { gi[g] = i; });
    var uid = {}, units = [], key = {}, el = [];
    Y.fields.forEach(function (f) {
      if (!(f.u in uid)) { uid[f.u] = units.length; units.push({ g: gi[f.g], ms: [] }); }
      var j = uid[f.u]; units[j].ms.push(f.n);
      var k = j + "\u0001" + f.n; /* fields of one unit with the same number of rows are exchangeable: merged with a multiplicity */
      if (k in key) el[key[k]].c++; else { key[k] = el.length; el.push({ u: j, g: gi[f.g], m: f.n, c: 1 }); }
    });
    return { el: el, units: units, anyRep: Y.fields.some(function (f) { return f.n > 1; }) };
  }
  var GL = {};
  function gaussLegendre(n) {  /* nodes and weights on (0, 1) */
    if (GL[n]) return GL[n];
    var x = new Float64Array(n), w = new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), pp = 0;
      for (var it = 0; it < 100; it++) {
        var p1 = 1, p2 = 0;
        for (var j = 1; j <= n; j++) { var p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
        pp = n * (z * p1 - p2) / (z * z - 1); var dz = p1 / pp; z -= dz; if (Math.abs(dz) < 1e-15) break;
      }
      x[i] = (1 - z) / 2; w[i] = 1 / ((1 - z * z) * pp * pp);
    }
    return (GL[n] = { x: x, w: w });
  }
  /* rate of Welch's t-test on rows ("row"), on field means ("field") or on unit means of field means ("unit"); shares vu, vs.
     nNodes: Gauss-Legendre nodes (default 64) */
  function exactRate(S, level, vu, vs, alpha, nNodes) {
    var ve = Math.max(1 - vu - vs, 1e-12), E = [], nU = S.units.length, vZ = 0;
    if (level === "unit") S.units.forEach(function (x, j) { var s = 0; x.ms.forEach(function (m) { s += vs + ve / m; }); E.push({ u: j, g: x.g, w: 1, c: 1, dv: vu + s / (x.ms.length * x.ms.length) }); });
    else { vZ = vu; S.el.forEach(function (x) { E.push({ u: x.u, g: x.g, w: level === "row" ? x.m : 1, c: x.c, dv: vs + ve / x.m, m: x.m }); }); }
    var W = [0, 0], K = [0, 0], cg = [0, 0], sV = [0, 0], sDv = [0, 0], T = new Float64Array(nU), cnt = new Float64Array(nU), j, g;
    E.forEach(function (x) { W[x.g] += x.c * x.w; K[x.g] += x.c; sV[x.g] += x.c * (level === "row" ? x.m : 1) * (x.dv + vZ); sDv[x.g] += x.c * (level === "row" ? x.m * x.m : 1) * x.dv; T[x.u] += x.c * x.w; cnt[x.u] += x.c; });
    for (g = 0; g < 2; g++) { var nn = level === "row" ? W[g] : K[g]; if (nn < 2) return NaN; cg[g] = 1 / ((nn - 1) * nn); }
    var sq = [0, 0]; for (j = 0; j < nU; j++) { var t = level === "row" ? T[j] : cnt[j]; sq[S.units[j].g] += t * t; }
    var ev = [0, 1].map(function (g) {  /* Welch-Satterthwaite terms, as fpr_ttest */
      if (level === "row") { var N = W[g]; return [(sV[g] - (sDv[g] + vZ * sq[g]) / N + ve * (N - K[g])) * cg[g], N - 1]; }
      return [cg[g] * (sV[g] - (sDv[g] + vZ * sq[g]) / K[g]), K[g] - 1];
    });
    var df = Math.pow(ev[0][0] + ev[1][0], 2) / (ev[0][0] * ev[0][0] / ev[0][1] + ev[1][0] * ev[1][0] / ev[1][1]), tc = Q.tCrit(df, alpha), t2 = tc * tc;
    var al = [1 / W[0], -1 / W[1]], Bm = [[al[0] * al[0] + t2 * cg[0] / W[0], al[0] * al[1]], [al[1] * al[0], al[1] * al[1] + t2 * cg[1] / W[1]]];
    var d = E.map(function (x) { return -t2 * cg[x.g] * x.w; }), xs = E.map(function (x, i) { return d[i] * x.dv; });
    var ext = level === "row" ? [0, 1].map(function (g) { return [t2 * ve * cg[g], W[g] - K[g]]; }).filter(function (q) { return q[1] > 0; }) : [];  /* |lambda|, df */
    var aVa = 0, au = new Float64Array(nU); E.forEach(function (x) { var a = al[x.g] * x.w; aVa += x.c * a * a * x.dv; au[x.u] += x.c * a; });
    for (j = 0; j < nU; j++) aVa += vZ * au[j] * au[j];
    var A = new Float64Array(nU), G = new Float64Array(nU), H = new Float64Array(nU);
    /* log|det(I - s M V)| and the sign of det(I - s M V) (the sign of the 2 x 2 factor: all other factors are positive) */
    function logdet(s) {
      var ld = 0, J = [0, 0], i; A.fill(0); G.fill(0); H.fill(0);
      for (i = 0; i < E.length; i++) {
        var x = E[i], e = 1 - s * xs[i], c = x.c; ld += c * Math.log(e);
        if (vZ > 0) { A[x.u] += c * d[i] / e; G[x.u] += c * x.w / e; H[x.u] += c * x.w * x.dv * d[i] / e; }
        J[x.g] += c * x.w * x.w * x.dv / e;
      }
      var Y = [J[0], J[1]], C = [[1, 0], [0, 1]];
      if (vZ > 0) for (j = 0; j < nU; j++) {
        var gu = S.units[j].g, md = 1 - s * vZ * A[j], X = H[j] + T[j] * vZ * A[j]; ld += Math.log(md);
        Y[gu] += vZ * T[j] * G[j];
        for (var r = 0; r < 2; r++) C[r][gu] -= s * s * vZ * Bm[r][gu] * X * G[j] / md;
      }
      for (r = 0; r < 2; r++) for (var h = 0; h < 2; h++) C[r][h] -= s * Bm[r][h] * Y[h];
      var d2 = C[0][0] * C[1][1] - C[0][1] * C[1][0];
      return { ld: ld + Math.log(Math.abs(d2)), neg: d2 < 0 };
    }
    /* the positive eigenvalue: det(I - s M V) changes sign at s = 1 / lp, and lp <= a'Va */
    var lo = 1 / aVa, hi = lo, k;
    for (k = 0; k < 400 && !logdet(hi).neg; k++) hi *= 2;
    if (k === 400) return 0;
    for (k = 0; k < 200 && hi / lo - 1 > 1e-15; k++) { var mid = Math.sqrt(lo * hi); if (logdet(mid).neg) hi = mid; else lo = mid; }
    var lp = 2 / (lo + hi), GLn = gaussLegendre(nNodes || 64), sum = 0;
    for (k = 0; k < GLn.x.length; k++) {
      var th = GLn.x[k] * Math.PI / 2, sn = Math.sin(th), cs = Math.cos(th), s = 1 / (lp * sn * sn);
      var lg = logdet(s).ld - Math.log(cs * cs / (sn * sn));                 /* log prod_j (1 + s |lambda_j|); s lp - 1 = cot^2 */
      ext.forEach(function (q) { lg += q[1] * Math.log1p(s * q[0]); });
      sum += GLn.w[k] * Math.exp(-0.5 * lg);
    }
    return Math.min(1, Math.max(0, sum));   /* (2/pi) int_0^{pi/2} = mean over (0, 1) */
  }
  /* Mann-Whitney on rows with the actual numbers of fields and rows (hierscope.fpr.fpr_mann_whitney); icc shares iu, is */
  function mwExact(S, iu, is, alpha) {
    var cnt = [0, 1].map(function (g) {
      var tot = 0, ss = 0, sm2 = 0, su = 0;
      S.units.forEach(function (x) { if (x.g !== g) return; var t = 0; x.ms.forEach(function (m) { tot += m; ss += m * (m - 1); sm2 += m * m; t += m; }); su += t * t; });
      return [[tot, ss, su - sm2, tot * tot - tot - ss - (su - sm2)], tot];
    });
    var r = [1, iu + is, iu, 0], V = 0;
    for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) V += cnt[0][0][i] * cnt[1][0][j] * Math.asin(Math.min((r[i] + r[j]) / 2, 1));
    V /= 2 * Math.PI * Math.pow(cnt[0][1] * cnt[1][1], 2);
    var na = cnt[0][1], nb = cnt[1][1], Wt = (na + nb + 1) / (12 * na * nb) / V;
    return Q.erfc(Q.zFromP(alpha) * Math.sqrt(Wt) / Math.SQRT2);
  }
  /* predicted error rates of an analysed table with a 90% uncertainty interval of the model-based rate. Groups between units: exact for the actual
     numbers of fields per unit and rows per field. Groups within units: balanced approximation (typical numbers).
     t-tests and mixed models use variance shares on the analysis scale; Mann-Whitney uses shares of the rank-normal scores. */
  function predictTable(Y, opts) {
    opts = opts || {}; var B = opts.B || 200, alpha = 0.05, u = rng(opts.seed || 1), nper = Y.layout === "within" ? Y.diffs.length : Math.max(2, Math.round(Y.cells.length / 2));
    /* the Mann-Whitney expression assumes no ties (as hierscope.fpr.predict_error_rates): not given when more than 5% of the
       values are tied, i.e. equal to at least one other value (0/1 outcomes, small counts, coarse rounding) */
    var allY = []; (Y.fields || []).forEach(function (fl) { fl.v.forEach(function (r) { allY.push(r.y); }); });
    var cnt = new Map(); allY.forEach(function (v) { cnt.set(v, (cnt.get(v) || 0) + 1); });
    var nTied = 0; cnt.forEach(function (c) { if (c > 1) nTied += c; });
    var tiedShare = allY.length ? nTied / allY.length : 0, mwTied = tiedShare > 0.05;
    var uR = rng((opts.seed || 1) + 7919), f = Math.max(1, Math.round(Y.kh)), m = Math.max(1, Math.round(Y.mh)), Yr = Y.layout === "between" && Y.N > Y.cells.length && !mwTied ? rankTable(Y) : null;
    var EX = Y.layout === "between" && !Y.mixed ? prepBetween(Y) : null;
    function design(cmp) { return { layout: Y.layout, n: nper, f: f, m: m, vu: cmp.vu, vs: cmp.vs, vug: cmp.vug }; }
    function rates(cmp, cmpR, grid) {
      var out = {};
      if (EX) {
        if (EX.anyRep) out.row = exactRate(EX, "row", cmp.vu, cmp.vs, alpha, grid);
        if (Y.hasField) out.field = exactRate(EX, "field", cmp.vu, cmp.vs, alpha, grid);
        out.unit = exactRate(EX, "unit", cmp.vu, cmp.vs, alpha, grid);
        if (Yr) out.mw = cmpR ? mwExact(EX, cmpR.vu, cmpR.vs, alpha) : NaN;
        return out;
      }
      root.FPR.gaussian(design(cmp), alpha, grid).forEach(function (x) { out[x[0]] = x[1]; });
      if (Yr) out.mw = cmpR ? mannWhitney(design(cmpR), alpha) : NaN;
      return out;
    }
    var est = components(Y, null); if (!est) return null;
    var estR = Yr ? components(Yr, null) : null;
    var point = rates(est, estR), keys = Object.keys(point), draws = keys.map(function () { return []; });
    for (var b = 0; b < B; b++) {
      var cmp = components(Y, u), cmpR = Yr ? components(Yr, uR) : null; if (!cmp) continue;
      var r = rates(cmp, cmpR, EX ? 32 : 4000); keys.forEach(function (k, i) { if (isFinite(r[k])) draws[i].push(r[k]); });
    }
    var res = {}; keys.forEach(function (k, i) { var s = draws[i].sort(function (a, b) { return a - b; }), q = function (p) { return s.length ? s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))] : NaN; }; res[k] = { fpr: point[k], lo: q(0.05), hi: q(0.95) }; });
    res._est = est; res._estRank = estR; res._design = { n: nper, f: f, m: m }; res._exact = !!EX;
    res._mwNote = mwTied && Y.layout === "between" ? "Mann–Whitney: predicted error not shown, " + Math.round(100 * tiedShare) + "% of the values are tied (the prediction assumes no ties, e.g. not for 0/1 values or small counts)." : null;
    return res;
  }
  /* Mann-Whitney test with normal approximation and tie correction */
  function mwTest(a, b) {
    var x = a.map(function (v) { return [v, 0]; }).concat(b.map(function (v) { return [v, 1]; })).sort(function (p, q) { return p[0] - q[0]; }), N = x.length, rk = new Array(N), tie = 0;
    for (var i = 0; i < N;) { var j = i; while (j + 1 < N && x[j + 1][0] === x[i][0]) j++; var r = (i + j) / 2 + 1, t = j - i + 1; tie += t * t * t - t; for (var k = i; k <= j; k++) rk[k] = r; i = j + 1; }
    var n1 = a.length, n2 = b.length, R1 = 0; x.forEach(function (p, i) { if (p[1] === 0) R1 += rk[i]; });
    var U = R1 - n1 * (n1 + 1) / 2, mu = n1 * n2 / 2, sd = Math.sqrt(n1 * n2 / 12 * ((N + 1) - tie / (N * (N - 1)))), z = sd > 0 ? (U - mu) / sd : 0;
    return { U: U, z: z, p: Q.erfc(Math.abs(z) / Math.SQRT2) };
  }
  function unitPrimary(kind, within, n, exposure) {
    return !!exposure || ((kind === "count" || kind === "binary") && n <= 8) ||
      (within && n < 4 && kind !== "count" && kind !== "binary");
  }
  // 0/1 outcomes simulated in the calibration study, as hierscope.stats.checked
  function binaryChecked(kind, within, n) { return kind === "binary" && !within && n >= 3 && n <= 11; }
  function recommendationScope(kind, within, n, groups, exposure) {
    var reasons = [];
    if (groups > 2) return {status: "outside validated scope", reasons: ["more than two groups"]};
    if (binaryChecked(kind, within, n)) reasons.push("binary outcomes: checked only in the calibration study (3-11 units per group), where the predicted rates did not meet all criteria");
    else if (kind === "binary" || kind === "proportion") reasons.push(kind + " outcomes were not calibrated by simulation");
    if (kind === "count" && n >= 9 && n <= 11) reasons.push("9-11 units: between-within calibration incomplete; observed rates up to 8.0%");
    if (kind === "count" && within && n > 8) reasons.push("within-unit counts above eight units were not simulated");
    if (exposure) reasons.push("exposure-adjusted unit-level rate inference was not simulated");
    if (n < 3) reasons.push("fewer than three units: outside simulated designs");
    return {status: reasons.length ? "extrapolated" : "validated", reasons: reasons};
  }
  function exposureRate(count, exposure) {
    if (!Number.isFinite(exposure) || exposure <= 0) throw new Error("Exposure must be finite and positive for every count");
    return count / exposure;
  }
  function verdict(x) {
    return x > .1 ? ["bad", "predicted rate > 10% (model-based)"] : x > .065 ?
      ["warn", "predicted rate > 6.5% (model-based)"] : ["ok", "predicted rate <= 6.5% (model-based)"];
  }
  // Measured accuracy with estimated components (calibration study): the same table and text as hierscope.calibration;
  // generated and checked by benchmarks/gd2_calibration/make_calibration_table.py.
  var MEASURED = {"continuous": {"between": {"Mann-Whitney on rows": {"3": [-5.5, 10.7, 92], "4": [-4.2, 9.0, 91], "6": [-3.0, 7.6, 91], "8": [-2.1, 6.4, 90]}, "t-test on rows": {"3": [-4.8, 11.0, 91], "4": [-3.3, 9.1, 90], "6": [-2.4, 7.7, 90], "8": [-1.6, 6.6, 89]}, "t-test on subunit means": {"3": [-1.6, 7.2, 89], "4": [-1.4, 5.8, 89], "6": [-0.7, 4.7, 90], "8": [-0.5, 3.8, 89]}, "t-test on units": {"3": [1.5, 1.5, 0], "4": [0.9, 0.9, 0], "6": [0.5, 0.5, 4], "8": [0.1, 0.1, 27]}}, "within": {"LMM without unit x group": {"3": [-3.8, 9.6, 90], "4": [-2.0, 8.1, 91], "6": [-1.7, 6.5, 90], "8": [-1.2, 5.2, 90]}, "paired t-test on units": {"3": [-0.2, 0.2, 0], "4": [0.0, 0.3, 0], "6": [0.1, 0.1, 0], "8": [0.1, 0.1, 0]}, "t-test on rows": {"3": [-5.6, 14.2, 93], "4": [-4.0, 12.6, 93], "6": [-3.4, 10.3, 91], "8": [-2.4, 8.6, 92]}, "t-test on subunit means": {"3": [0.8, 6.7, 92], "4": [0.8, 6.0, 91], "6": [1.0, 4.8, 89], "8": [0.8, 4.1, 90]}}}, "binary": {"between": {"t-test on rows": {"3": [-3.8, 11.7, 90], "4": [-3.3, 9.7, 89], "6": [-2.0, 7.6, 88], "8": [-1.8, 6.5, 89], "9": [-1.6, 6.1, 89], "10": [-1.3, 5.8, 89], "11": [-0.8, 5.4, 88]}, "t-test on subunit means": {"3": [-2.5, 6.9, 90], "4": [-2.1, 5.5, 89], "6": [-1.3, 4.1, 89], "8": [-1.1, 3.5, 89], "9": [-1.2, 3.2, 88], "10": [-0.7, 3.0, 90], "11": [-0.8, 2.8, 88]}, "t-test on units": {"3": [1.3, 1.3, 0], "4": [0.9, 0.9, 0], "6": [0.5, 0.5, 0], "8": [0.2, 0.2, 0], "9": [0.1, 0.1, 0], "10": [0.2, 0.3, 0], "11": [0.2, 0.2, 0]}}}, "count": {"between": {"t-test on subunit means": {"9": [-0.6, 4.1, 89], "10": [-0.6, 3.8, 88], "11": [-0.3, 3.7, 87]}, "t-test on units": {"9": [0.1, 0.3, 0], "10": [0.1, 0.3, 0], "11": [0.1, 0.2, 0]}}}};
  var CAL_LABEL = {continuous: "continuous outcomes", binary: "0/1 outcomes", count: "counts", proportion: "proportions"};
  function measuredAccuracy(analysis, n, layout, kind, exposure) {
    var known = Object.keys(MEASURED).some(function (k) { return Object.keys(MEASURED[k]).some(function (l) { return analysis in MEASURED[k][l]; }); });
    if (n === null || n === undefined || !known) return null;
    kind = kind === "positive_skewed" ? "continuous" : kind || "continuous";
    var label = (CAL_LABEL[kind] || kind) + ", groups " + layout + " units",
      tab = exposure ? null : ((MEASURED[kind] || {})[layout] || {})[analysis];
    if (!tab) return "not in the calibration study (" + (exposure ? "exposure rates, groups " + layout + " units" : label) + ")";
    var ks = Object.keys(tab).map(Number), lo = Math.min.apply(null, ks), per = layout === "between" ? "units per group" : "units";
    if (n < lo) return "not calibrated below " + lo + " " + per + " (" + label + ")";
    var k = Math.max.apply(null, ks.filter(function (m) { return m <= n; })), dev = tab[k][0], mae = tab[k][1].toFixed(1),
      where = label + ", " + k + " " + per + (n === k ? "" : ", the nearest simulated number below " + n);
    if (Math.abs(dev) < 0.5) return "calibration study: within 0.5 points on average (mean absolute error " + mae + "; " + where + ")";
    return "calibration study: " + Math.abs(dev).toFixed(1) + " points " + (dev < 0 ? "too low" : "too high") +
      " on average (mean absolute error " + mae + "; " + where + ")" + (tab[k][2] >= 80 ? "; rely on the 90% interval" : "");
  }
  Object.assign(root.FPR, {measuredAccuracy: measuredAccuracy, binaryChecked: binaryChecked, _MEASURED: MEASURED});
  Object.assign(root.FPR, {unitPrimary: unitPrimary, recommendationScope: recommendationScope, exposureRate: exposureRate, verdict: verdict});
  Object.assign(root.FPR, { mannWhitney: mannWhitney, predictTable: predictTable, mwTest: mwTest, _components: components, _rng: rng, _chi2: chi2, _qnorm: qnorm, _rankNormal: rankNormal,
    _prepBetween: prepBetween, _exactRate: exactRate, _mwExact: mwExact });
})(typeof window !== "undefined" ? window : globalThis);
