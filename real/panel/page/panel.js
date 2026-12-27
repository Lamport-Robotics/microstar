import { Body } from "./body.js";

const $ = id => document.getElementById(id);
const post = (path, body = {}) => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

const SAY = {
  away: "Microstar doesn't answer.",
  resting: "Resting. The servos have no power.",
  rising: "Getting up. Keep your hands clear.",
  up: matchMedia("(pointer: coarse)").matches ? "Hold an arrow to walk." : "Hold a key to walk.",
  sitting: "Sitting down.",
  lost: "The connection is gone. Without it Microstar stands still.",
};
// forward m/s, left m/s, turn rad/s
const GO = { W: [.25, 0, 0], S: [-.1, 0, 0], Q: [0, .08, 0], E: [0, -.08, 0], A: [0, 0, .8], D: [0, 0, -.8] };
const ACT = { J: 4, B: 5, X: 6, 1: 1, 2: 2, 3: 3 };

let mode = "closed", feed = null, body = null;
try { body = new Body($("stage")); } catch (e) { console.error(e); }

// ---- the door

async function knock() {
  const me = await (await fetch("/me")).json();
  if (me.in) return open();
  const first = me.new && me.local;
  $("ask").textContent = first ? "Choose a password" : "Password";
  $("password").autocomplete = first ? "new-password" : "current-password";
  $("door").dataset.to = first ? "/password" : "/login";
  $("wrong").textContent = first ? "At least 8 characters. You need it every time." : "";
  $("door").hidden = false;
  if (me.new && !me.local) {      // from somewhere else nobody can choose it
    $("ask").textContent = "There is no password yet";
    $("wrong").textContent = "Choose it on the computer that this page comes from, then load it again here.";
    document.querySelector("#door .line").hidden = true;
    return body?.size();
  }
  $("password").focus();
  body?.size();
}

$("door").onsubmit = async e => {
  e.preventDefault();
  const r = await post($("door").dataset.to, { password: $("password").value }).catch(() => null);
  $("password").value = "";
  if (r?.ok) { $("door").hidden = true; open(); }
  else $("wrong").textContent = r ? (await r.json()).error : "Microstar doesn't answer.";
};

$("leave").onclick = async () => { await post("/logout"); location.reload(); };

function open() {
  $("desk").hidden = $("health").hidden = $("leave").hidden = false;
  body?.wake();
  show({ mode: "away", note: "" });
  feed = new EventSource("/state");
  feed.onmessage = e => show(JSON.parse(e.data));
  feed.onerror = async () => {
    show({ mode: "lost" });
    const me = await fetch("/me").then(r => r.json()).catch(() => null);
    if (me && !me.in) location.reload();
    else if (feed.readyState === EventSource.CLOSED) setTimeout(() => { feed.close(); open(); }, 1000);
  };
}

// the keys on the glass of a phone cover the lower half of the page
const seen = window.visualViewport;
if (seen) seen.onresize = seen.onscroll = () => {
  $("door").style.setProperty("--typing", Math.max(0, innerHeight - seen.height - seen.offsetTop) + "px");
  body?.size();
};

function show(s) {
  if (s.at) {
    body?.feel(s);
    $("battery").textContent = s.volts.toFixed(1) + " V";
    $("battery").className = s.volts < 7.1 ? "low" : "";
    $("heat").textContent = Math.round(s.heat) + " °C";
    $("heat").className = s.heat > 68 ? "low" : "";
  } else if (s.mode !== "sitting") {
    $("battery").textContent = $("heat").textContent = "";
    $("battery").className = $("heat").className = "";
  }
  const text = s.note && (s.mode === "away" || s.mode === "resting") ? s.note : SAY[s.mode];
  if ($("say").textContent !== text) $("say").textContent = text;
  if (mode === s.mode) return;
  mode = document.body.dataset.mode = s.mode;
  const up = mode === "up" || mode === "rising";
  $("main").textContent = up || mode === "sitting" ? "Sit down" : "Stand up";
  $("main").disabled = !(up || mode === "resting");
  for (const b of document.querySelectorAll("[data-go], [data-act]")) b.disabled = mode !== "up";
  if (mode !== "up") let_go();
}

// ---- the desk

const held = new Set();
let busy = false, still = true;

async function go() {
  if (busy || mode !== "up" || (!held.size && still)) return;
  const v = [0, 0, 0];
  for (const k of held) GO[k].forEach((x, i) => v[i] += x);
  if (v[0] > 0 && v[2]) { v[0] = .2; v[2] = Math.sign(v[2]) * .6; }      // round a bend
  still = !held.size;
  busy = true;
  await post("/go", { forward: v[0], left: v[1], turn: v[2] }).catch(() => {});
  busy = false;
  if (!held.size && !still) go();
}
setInterval(go, 100);

function press(k, down) {
  if (mode !== "up" && down) return;
  down ? held.add(k) : held.delete(k);
  document.querySelector(`[data-go="${k}"]`).classList.toggle("on", down);
  go();
}
function let_go() { for (const k of [...held]) press(k, false); }

function act(k) {
  if (mode !== "up") return;
  post("/act", { act: k }).catch(() => {});
  const b = document.querySelector(`[data-act="${k}"]`);
  b.classList.add("on");
  setTimeout(() => b.classList.remove("on"), 160);
}

function power() {
  if (mode === "up" || mode === "rising") post("/sit").catch(() => {});
  else if (mode === "resting") post("/stand").catch(() => {});
}

for (const b of document.querySelectorAll("[data-go]")) {
  b.onpointerdown = e => { b.setPointerCapture(e.pointerId); press(b.dataset.go, true); };
  b.onpointerup = b.onpointercancel = b.onlostpointercapture = () => press(b.dataset.go, false);
  b.oncontextmenu = e => e.preventDefault();
}
for (const b of document.querySelectorAll("[data-act]")) b.onclick = () => act(+b.dataset.act);
$("main").onclick = power;

const name = e => e.code.startsWith("Key") ? e.code.slice(3) : e.code.startsWith("Digit") ? e.code.slice(5) : { ArrowUp: "W", ArrowDown: "S", ArrowLeft: "A", ArrowRight: "D" }[e.code];
addEventListener("keydown", e => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey || e.target.tagName === "INPUT") return;
  const k = name(e);
  if (GO[k]) { e.preventDefault(); press(k, true); }
  else if (ACT[k]) act(ACT[k]);
  else if (e.code === "Escape" && (mode === "up" || mode === "rising")) power();
});
addEventListener("keyup", e => { const k = name(e); if (GO[k]) press(k, false); if (e.key === "Meta") let_go(); });
addEventListener("blur", let_go);
document.addEventListener("visibilitychange", () => document.hidden && let_go());

knock().catch(() => { $("door").hidden = false; $("wrong").textContent = "Microstar doesn't answer."; });
