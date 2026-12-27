// Finds the beats in a song: when each one is, in seconds. Loud changes in the low notes and in all of
// them give a curve, the curve gives a pace, and the beats are the way through its peaks that keeps to
// that pace best.

const HZ = 100;     // of the curve
export const SLOWEST = 76, FASTEST = 152;       // what it can dance to, beats a minute

function curve(x, rate) {
  const step = rate / HZ, n = Math.floor(x.length / step), out = new Float32Array(n), k = 1 - Math.exp(-2 * Math.PI * 160 / rate);
  let low = 0, was = [0, 0], i = 0;
  for (let f = 0; f < n; f++) {
    let a = 0, b = 0, end = Math.floor((f + 1) * step), m = end - i;
    for (; i < end; i++) { low += k * (x[i] - low); a += low * low; b += (x[i] - low) ** 2; }
    const now = [Math.log1p(1e4 * a / m), Math.log1p(1e4 * b / m)];
    out[f] = Math.max(0, now[0] - was[0]) + .5 * Math.max(0, now[1] - was[1]);
    was = now;
  }
  // what is loud against the second around it
  const mean = new Float32Array(n + 1);
  for (let f = 0; f < n; f++) mean[f + 1] = mean[f] + out[f];
  const flat = out.map((v, f) => { const a = Math.max(0, f - 50), b = Math.min(n, f + 50); return Math.max(0, v - (mean[b] - mean[a]) / (b - a)); });
  let size = 0;
  for (const v of flat) size += v * v;
  size = Math.sqrt(size / n) || 1;
  return flat.map(v => v / size);
}

export function beats(x, rate) {
  const c = curve(x, rate), n = c.length;
  if (n < 5 * HZ) return [];
  const same = lag => { let s = 0; for (let f = lag; f < n; f++) s += c[f] * c[f - lag]; return s / (n - lag); };
  // the period is rarely a whole number of steps, so its double may lie a little beside
  const near = (lag, far) => { let s = 0; for (let l = lag - far; l <= lag + far; l++) s = Math.max(s, same(l)); return s; };
  let best = 0, period = 0;
  for (let lag = Math.round(6000 / FASTEST); lag <= 6000 / SLOWEST; lag++) {
    const s = (same(lag) + near(2 * lag, 1) + near(4 * lag, 2)) * Math.exp(-.5 * (Math.log2(6000 / lag / 112) / .9) ** 2);
    if (s > best) best = s, period = lag;
  }
  if (!period) return [];
  const score = new Float32Array(n), from = new Int32Array(n).fill(-1), lo = Math.round(period * .75), hi = Math.round(period * 1.33);
  const cost = Array.from({ length: hi + 1 }, (_, l) => l ? 60 * Math.log(l / period) ** 2 : 0);
  for (let f = 0; f < n; f++) {
    let top = 0;
    for (let l = lo; l <= hi && l <= f; l++) { const s = score[f - l] - cost[l]; if (s > top) top = s, from[f] = f - l; }
    score[f] = c[f] + top;
  }
  let f = n - 1;
  for (let i = n - hi; i < n; i++) if (score[i] > score[f]) f = i;
  const out = [];
  for (; f >= 0; f = from[f]) out.unshift(f / HZ);
  return out;
}

// How many beats there have been at `t`, and their pace there, from the times of all of them.
export function count(times, t) {
  let a = 0, b = times.length - 1;
  while (b - a > 1) { const m = a + b >> 1; times[m] <= t ? a = m : b = m; }
  const from = Math.max(0, a - 4), to = Math.min(times.length - 1, b + 4);       // one gap alone is a little rough
  return { beat: Math.max(0, a + (t - times[a]) / (times[b] - times[a])), pace: 60 * (to - from) / (times[to] - times[from]) };
}
