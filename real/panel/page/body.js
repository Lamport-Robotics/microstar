// Microstar as its joints say it is. It is drawn on the floor by what touches it: the lowest point of
// the body stays where it is, so the walk on the page is the walk that the legs really do.
import * as T from "/vendor/three.module.js";

const JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
  "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"];
const REST = [-.011, -.074, -.325, 1.037, 1.501, -1.502, -.095, 0, 0, .011, .074, .325, -1.037, -1.501];     // as it sits
const UP = new T.Vector3(0, 0, 1), DOWN = new T.Vector3(0, 0, -1);
const GROUND = 0xcfcbc2;

export class Body {
  constructor(canvas) {
    const r = this.renderer = new T.WebGLRenderer({ canvas, antialias: true });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.shadowMap.enabled = true;
    r.shadowMap.type = T.PCFSoftShadowMap;
    r.toneMapping = T.NeutralToneMapping;
    const s = this.scene = new T.Scene();
    s.background = new T.Color(GROUND);
    s.fog = new T.Fog(GROUND, 1.6, 3.4);
    s.environment = this.room();
    this.camera = new T.PerspectiveCamera(24, 1, .05, 12);
    this.camera.up.copy(UP);
    this.around = .62; this.above = .2; this.light = 0; this.awake = false;

    this.sun = new T.DirectionalLight(0xfff4e6, 0);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.radius = 5;
    Object.assign(this.sun.shadow.camera, { left: -.35, right: .35, top: .35, bottom: -.35, near: .1, far: 3 });
    this.sun.shadow.bias = -.0004; this.sun.shadow.normalBias = .0015;
    s.add(this.sun, this.sun.target);

    const floor = new T.Mesh(new T.CircleGeometry(9, 48), new T.ShadowMaterial({ opacity: .34 }));
    floor.receiveShadow = true;
    s.add(floor);
    this.floor = floor;

    // where its feet have been
    this.prints = new T.InstancedMesh(new T.ShapeGeometry(sole()), new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, toneMapped: false, depthWrite: false }), 40);
    this.prints.frustumCulled = false;
    this.prints.renderOrder = -1;       // the shadow falls on them
    this.marks = [];
    for (let i = 0; i < 40; i++) { this.prints.setMatrixAt(i, new T.Matrix4().makeScale(0, 0, 0)); this.prints.setColorAt(i, s.background); }
    s.add(this.prints);

    this.root = new T.Group();
    s.add(this.root);
    this.at = REST.slice(); this.want = REST.slice();
    this.turn = new T.Quaternion(); this.goal = new T.Quaternion();
    this.faces = null; this.held = null; this.place = new T.Vector3(); this.look = new T.Vector3(0, 0, .13);
    this.load();
    this.hands(canvas);
    new ResizeObserver(() => this.size()).observe(canvas);
    this.size();
    r.setAnimationLoop(t => this.draw(t));
  }

  // big soft lamps for the shells to mirror
  room() {
    const s = new T.Scene(), box = new T.BoxGeometry();
    const put = (light, p, size) => {
      const m = new T.Mesh(box, new T.MeshBasicMaterial({ color: new T.Color(light, light, light * .97), side: T.DoubleSide }));
      m.position.set(...p); m.scale.set(...size); s.add(m);
    };
    put(.55, [0, 0, 0], [12, 12, 12]);
    put(7, [0, 0, 5.4], [5, 5, .1]);
    put(5, [5.4, -2, 2], [.1, 3, 4]);
    put(2.5, [-5.4, 2, 1], [.1, 5, 3]);
    const g = new T.PMREMGenerator(this.renderer), t = g.fromScene(s, .03).texture;
    g.dispose();
    return t;
  }

  async load() {
    const [bodies, blob] = await Promise.all([fetch("body.json").then(r => r.json()), fetch("body.bin").then(r => r.arrayBuffer())]);
    const groups = [];
    this.joints = {}; this.touch = [];
    for (const b of bodies) {
      const g = new T.Group();
      g.position.set(...b.at);
      g.quaternion.set(b.turn[1], b.turn[2], b.turn[3], b.turn[0]);
      if (b.joint) this.joints[b.joint] = { g, rest: g.quaternion.clone(), axis: new T.Vector3(...b.axis) };
      (b.parent < 0 ? this.root : groups[b.parent]).add(g);
      if (b.parent < 0) { g.position.set(0, 0, 0); g.quaternion.identity(); }
      groups.push(g);
      for (const p of b.touch) this.touch.push({ g, p: new T.Vector3(...p), foot: /ankle/.test(b.name) && g });
      for (const p of b.parts) {
        const geo = new T.BufferGeometry();
        let o = p.at;
        geo.setAttribute("position", new T.InterleavedBufferAttribute(new T.InterleavedBuffer(new Uint16Array(blob, o, p.vertices * 4), 4), 3, 0, true));
        o += p.vertices * 8;
        geo.setAttribute("normal", new T.InterleavedBufferAttribute(new T.InterleavedBuffer(new Int8Array(blob, o, p.vertices * 4), 4), 3, 0, true));
        o += p.vertices * 4;
        geo.setIndex(new T.BufferAttribute(new Uint32Array(blob, o, p.faces * 3), 1));
        const dark = Math.max(...p.colour) < .3;
        const m = new T.Mesh(geo, new T.MeshStandardMaterial({ color: new T.Color().setRGB(...p.colour, T.SRGBColorSpace), roughness: dark ? .5 : .62 }));
        m.scale.setScalar(p.size);
        m.position.set(...p.low);
        m.castShadow = m.receiveShadow = true;
        g.add(m);
      }
    }
    this.ready = true;
  }

  wake() { this.awake = true; this.size(); }

  feel(s) {
    this.want = s.at;
    // the way it lay before, turned by what the gyro says and set right by what is down
    const down = new T.Vector3(...s.down).normalize();
    if (this.faces !== null) this.goal.premultiply(new T.Quaternion().setFromAxisAngle(UP, s.faces - this.faces));
    this.faces = s.faces;
    this.goal.premultiply(new T.Quaternion().setFromUnitVectors(down.applyQuaternion(this.goal), DOWN)).normalize();
    // a page that nobody sees isn't drawn, and still has to count the steps
    if (!this.felt || performance.now() - (this.then ?? 0) > 120) {
      this.felt = true;
      this.at = s.at.slice();
      this.turn.copy(this.goal);
      if (this.ready) this.stand();
    }
  }

  // sets the joints and puts what is lowest on the floor
  stand() {
    const q = new T.Quaternion(), v = new T.Vector3();
    JOINTS.forEach((n, i) => { const j = this.joints[n]; j.g.quaternion.copy(j.rest).multiply(q.setFromAxisAngle(j.axis, this.at[i])); });
    this.root.quaternion.copy(this.turn);
    this.root.position.copy(this.place);
    this.root.updateMatrixWorld(true);
    let low = null, z = Infinity;
    for (const t of this.touch) {
      v.copy(t.p).applyMatrix4(t.g.matrixWorld);
      // it stays with the same point unless another is clearly lower
      const h = v.z - (t === this.held?.t ? .0012 : 0);
      if (h < z) { z = h; low = t; }
    }
    v.copy(low.p).applyMatrix4(low.g.matrixWorld);
    if (this.held) {
      const w = low === this.held.t ? v : new T.Vector3().copy(this.held.t.p).applyMatrix4(this.held.t.g.matrixWorld);
      const dx = this.held.x - w.x, dy = this.held.y - w.y;
      this.place.x += dx; this.place.y += dy;
      v.x += dx; v.y += dy;
    }
    this.place.z -= v.z;
    if (low.foot && low.foot !== this.held?.t.foot && this.turn_up() > .9) this.print(low.foot);
    this.held = { t: low, x: v.x, y: v.y };
    this.root.position.copy(this.place);
    this.root.updateMatrixWorld(true);
  }

  turn_up() { return new T.Vector3(0, 0, 1).applyQuaternion(this.turn).z; }

  print(foot) {
    const c = new T.Vector3(), n = this.touch.filter(t => t.foot === foot);
    for (const t of n) c.add(new T.Vector3().copy(t.p).applyMatrix4(foot.matrixWorld));
    c.divideScalar(n.length);
    const f = new T.Vector3(1, 0, 0).applyQuaternion(this.turn), last = this.marks.findLast(m => m.foot === foot);
    if (last && Math.hypot(last.x - c.x, last.y - c.y) < .012) return;
    this.marks.push({ foot, x: c.x, y: c.y, a: Math.atan2(f.y, f.x), t: performance.now() });
    if (this.marks.length > 40) this.marks.shift();
  }

  hands(canvas) {
    let from = null;
    canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); from = [e.clientX, e.clientY]; };
    canvas.onpointermove = e => {
      if (!from) return;
      this.around -= (e.clientX - from[0]) * .006;
      this.above = Math.max(.04, Math.min(1.2, this.above + (e.clientY - from[1]) * .004));
      from = [e.clientX, e.clientY];
    };
    canvas.onpointerup = canvas.onpointercancel = () => { from = null; };
  }

  size() {
    const c = this.renderer.domElement, w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // in the middle of what the keys and the headline leave free
    const top = document.querySelector("header").getBoundingClientRect().bottom, desk = [...document.querySelectorAll("#door, .power")].find(e => e.offsetHeight);
    const under = desk ? desk.getBoundingClientRect().top : h * .8, free = Math.max(120, under - top);
    this.far = Math.max(.52 * h / free / (2 * Math.tan(this.camera.fov * Math.PI / 360)), .52 / this.camera.aspect / (2 * Math.tan(this.camera.fov * Math.PI / 360)));
    this.scene.fog.near = this.far + .4;
    this.scene.fog.far = this.far + 2.2;
    this.camera.setViewOffset(w, h, 0, h / 2 - (top + under) / 2, w, h);
    this.camera.updateProjectionMatrix();
  }

  draw(now) {
    const dt = Math.min(.1, (now - (this.then ?? now)) / 1000);
    this.then = now;
    if (!this.ready) return;
    const near = 1 - Math.exp(-dt * 28);
    this.at = this.at.map((x, i) => x + (this.want[i] - x) * near);
    this.turn.slerp(this.goal, near);
    this.stand();

    this.light += ((this.awake ? 1 : .12) - this.light) * (1 - Math.exp(-dt * 2.2));
    this.sun.intensity = 2.6 * this.light;
    this.scene.environmentIntensity = .15 + .75 * this.light;
    this.floor.material.opacity = .1 + .26 * this.light;

    const c = this.scene.background, m = new T.Matrix4(), q = new T.Quaternion(), col = new T.Color();
    this.marks.forEach((k, i) => {
      const old = (now - k.t) / 25000;
      m.compose(new T.Vector3(k.x, k.y, .0004 + i * 1e-6), q.setFromAxisAngle(UP, k.a), new T.Vector3(1, 1, 1).multiplyScalar(old < 1 ? 1 : 0));
      this.prints.setMatrixAt(i, m);
      this.prints.setColorAt(i, col.copy(c).multiplyScalar(1 - .34 * Math.max(0, 1 - old)));
    });
    this.prints.count = Math.max(1, this.marks.length);
    this.prints.instanceMatrix.needsUpdate = this.prints.instanceColor.needsUpdate = true;

    const p = this.root.position, near2 = Math.hypot(p.x - this.look.x, p.y - this.look.y) > .3 ? 1 : 1 - Math.exp(-dt * 3.5);
    this.look.x += (p.x - this.look.x) * near2;
    this.look.y += (p.y - this.look.y) * near2;
    const l = this.look;
    this.sun.target.position.set(l.x, l.y, .1);
    this.sun.position.set(l.x + .5, l.y - .7, 1.5);
    this.camera.position.set(l.x + Math.cos(this.around) * Math.cos(this.above) * this.far, l.y - Math.sin(this.around) * Math.cos(this.above) * this.far, l.z + Math.sin(this.above) * this.far);
    this.camera.lookAt(l.x, l.y, l.z);
    this.renderer.render(this.scene, this.camera);
  }
}

function sole() {
  const s = new T.Shape(), x = .026, y = .0145, r = .009;
  s.moveTo(-x + r, -y).lineTo(x - r, -y).quadraticCurveTo(x, -y, x, -y + r).lineTo(x, y - r).quadraticCurveTo(x, y, x - r, y)
    .lineTo(-x + r, y).quadraticCurveTo(-x, y, -x, y - r).lineTo(-x, -y + r).quadraticCurveTo(-x, -y, -x + r, -y);
  return s;
}
