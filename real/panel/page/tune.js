// The music it dances to, worked out sample by sample, so there is no recording and nobody else's song.
// 64 beats: a bounce, side to side, twists, down low and up, twice over.

export const PACE = 112;
const BEATS = 64;
const hz = n => 440 * 2 ** ((n - 69) / 12);

export function tune(rate) {
  const beat = 60 / PACE * rate, out = new Float32Array(Math.round(BEATS * beat));
  let dice = 7;
  const noise = () => (dice = dice * 48271 % 2147483647) / 1073741823.5 - 1;
  const add = (at, long, f) => {
    const from = Math.round(at * beat), n = Math.round(long * rate);
    for (let i = 0; i < n; i++) out[(from + i) % out.length] += f(i / rate) * Math.min(1, (n - i) / 200);     // the end rings on into the beginning
  };
  const kick = at => add(at, .22, t => .85 * Math.sin(2 * Math.PI * (48 * t + 5.5 * (1 - Math.exp(-t * 32)))) * Math.exp(-t * 13));
  const clap = at => add(at, .16, t => .3 * noise() * (Math.exp(-t * 34) + .5 * Math.exp(-(((t - .012) / .003) ** 2))));
  let last = 0;
  const hat = (at, loud) => add(at, .05, t => { const x = noise(), y = x - last; last = x; return loud * y * Math.exp(-t * 90); });
  const bass = (at, note, long) => add(at, long, t => {
    const p = hz(note) * t % 1, body = Math.sin(2 * Math.PI * p) + .45 * Math.sin(4 * Math.PI * p) + .2 * Math.sin(6 * Math.PI * p);
    return .34 * Math.tanh(1.4 * body) * Math.min(1, t * 300) * Math.exp(-t * 3.2);
  });
  const pluck = (at, note, loud = .15) => add(at, .5, t => {
    const w = 2 * Math.PI * hz(note) * t;
    return loud * (Math.sin(w + 2.2 * Math.exp(-t * 16) * Math.sin(2 * w)) + .25 * Math.sin(3 * w) * Math.exp(-t * 20)) * Math.min(1, t * 500) * Math.exp(-t * 8);
  });
  const roots = [45, 45, 41, 43];                    // A, A, F, G: two beats' worth of each half bar
  const line = [[0, 69], [.75, 72], [1.5, 76], [2.5, 74], [3, 72], [3.5, 69]];
  const answer = [[0, 76], [.5, 74], [1.5, 72], [2, 69], [2.75, 67], [3.5, 69]];
  for (let bar = 0; bar < BEATS / 4; bar++) {
    const at = bar * 4, part = (bar >> 1) % 4, root = roots[bar % 4], low = part === 3;
    for (let b = 0; b < 4; b++) {
      kick(at + b);
      if (b % 2 && !(low && bar % 2 === 0)) clap(at + b);
      hat(at + b + .5, .11);
      if (part === 2) hat(at + b + .25, .05), hat(at + b + .75, .05);
    }
    for (const [b, up, long] of [[0, 0, .3], [.75, 0, .18], [1.5, 12, .2], [2, 0, .3], [2.75, 7, .18], [3.5, 12, .2]]) bass(at + b, root - 12 + up, long);
    if (part || bar > 7) for (const [b, n] of bar % 2 ? answer : line) pluck(at + b, n - (low ? 12 : 0) + (part === 2 ? 12 : 0), low ? .2 : .15);
    if (part === 1 || part === 3) for (const b of [.5, 1.5, 2.5, 3.5]) for (const up of [12, 15 + (root !== 45), 19]) pluck(at + b, root + up, .055);
  }
  let top = 0;
  for (const x of out) top = Math.max(top, Math.abs(x));
  for (let i = 0; i < out.length; i++) out[i] = Math.tanh(out[i] / top * 1.5) * .8;
  return out;
}
