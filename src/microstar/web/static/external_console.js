import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export function validateConsoleConfig(config) {
  if (config.schema_version !== 2 || config.units !== 'm' ||
      config.quaternion_order !== 'wxyz' || config.quaternion_direction !== 'body_to_world' ||
      config.quaternion_frame !== 'body_forward_left_up' ||
      JSON.stringify(config.gltf_position_from_body) !== JSON.stringify(['x', 'z', '-y']) ||
      !/^[A-Za-z0-9_-]+\.glb$/.test(config.model) || !config.root_node ||
      !Number.isFinite(config.home_trunk_height_m) || !Array.isArray(config.joints) || !config.joints.length) {
    throw new Error('Unsupported remote model');
  }
  const names = new Set();
  for (const joint of config.joints) {
    if (names.has(joint.name) || !joint.name || !joint.node ||
        !Array.isArray(joint.axis) || joint.axis.length !== 3 || !joint.axis.every(Number.isFinite) ||
        Math.abs(Math.hypot(...joint.axis) - 1) > 1e-5 || !Number.isFinite(joint.home_radians)) {
      throw new Error('Invalid joints in the remote model');
    }
    names.add(joint.name);
  }
  return config;
}

export function updateConsolePose(state, trunk, joints) {
  if (!state?.online || !Number.isFinite(state.age_ms) || state.age_ms < 0 || state.age_ms >= 500) {
    throw new Error('Robot data is old or offline, keeping the last pose');
  }
  const q = state.imu?.quaternion_wxyz;
  if (!state.imu?.valid || !Array.isArray(q) || q.length !== 4 || !q.every(Number.isFinite) ||
      Math.abs(Math.hypot(...q) - 1) > .05 || !Array.isArray(state.servos)) {
    throw new Error('Invalid robot pose, keeping the last pose');
  }
  const servos = new Map(state.servos.map(servo => [servo.name, servo]));
  const updates = [];
  for (const [name, joint] of joints) {
    const servo = servos.get(name);
    if (!servo?.valid || servo.online === false || !Number.isFinite(servo.radians)) {
      throw new Error(`Servo ${name} has no valid data, keeping the last pose`);
    }
    updates.push([joint, servo.radians]);
  }
  const [w, x, y, z] = q;
  trunk.quaternion.set(x, y, z, w).normalize();
  for (const [joint, radians] of updates) joint.node.quaternion.setFromAxisAngle(joint.axis, radians);
}

export class ExternalConsole {
  constructor({scene, onModel, onRemove, onStatus}) {
    Object.assign(this, {scene, onModel, onRemove, onStatus});
    this.generation = 0;
  }

  async request(base, resource, signal, name) {
    const params = new URLSearchParams({base, resource});
    if (name) params.set('name', name);
    const response = await fetch(`/console-read?${params}`, {
      signal: AbortSignal.any([signal, AbortSignal.timeout(resource === 'model' ? 60000 : 8000)]), cache: 'no-store',
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.error || `Console read failed HTTP ${response.status}`);
    }
    return response;
  }

  disconnect() {
    this.generation++;
    this.abort?.abort();
    clearTimeout(this.timer);
    if (this.rig) {
      this.scene.remove(this.rig.rootPose);
      this.rig.rootPose.traverse(object => {
        if (!object.isMesh) return;
        object.geometry.dispose();
        for (const material of Array.isArray(object.material) ? object.material : [object.material]) material.dispose();
      });
      this.scene.remove(this.rig.forceGroup);
      this.rig = null;
      this.onRemove();
    }
    this.onStatus('Robot not connected');
  }

  async connect(address) {
    this.disconnect();
    const generation = this.generation;
    const url = new URL(address);
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password ||
        url.pathname !== '/' || url.search || url.hash) throw new Error('Enter the console address, for example http://192.168.34.152:8090/');
    this.abort = new AbortController();
    const signal = this.abort.signal;
    this.onStatus('Connecting to the robot…');
    const config = validateConsoleConfig(await (await this.request(url.href, 'config', signal)).json());
    if (generation !== this.generation) return;
    this.onStatus('Downloading the robot 3D model… (up to 60 s)');
    const response = await this.request(url.href, 'model', signal, config.model);
    const contents = await response.arrayBuffer();
    if (generation !== this.generation) return;
    this.onStatus('Reading the robot 3D model…');
    const gltf = await new GLTFLoader().parseAsync(contents, '');
    if (generation !== this.generation) return;
    const trunk = gltf.scene.getObjectByName(config.root_node);
    if (!trunk) throw new Error('Remote model has no body node');
    const joints = new Map();
    for (const joint of config.joints) {
      const node = gltf.scene.getObjectByName(joint.node);
      if (!node) throw new Error(`Remote model has no joint ${joint.name}`);
      const axis = new THREE.Vector3(...joint.axis);
      node.quaternion.setFromAxisAngle(axis, joint.home_radians);
      joints.set(joint.name, {node, axis});
    }
    gltf.scene.position.y = config.home_trunk_height_m;
    const forceGroup = new THREE.Group();
    forceGroup.visible = false;
    this.rig = {id: 'live-console', label: 'Live robot pose (read only)', external: true,
      rootPose: gltf.scene, forceGroup};
    this.scene.add(gltf.scene, forceGroup);
    this.onModel(this.rig);
    const poll = async () => {
      if (generation !== this.generation) return;
      const started = performance.now();
      try {
        const state = await (await this.request(url.href, 'state', signal)).json();
        if (generation !== this.generation) return;
        state.age_ms += performance.now() - started;
        updateConsolePose(state, trunk, joints);
        this.onStatus('Live robot · read only · height is for display');
      } catch (error) {
        if (generation !== this.generation) return;
        this.onStatus(`Robot not updated: ${error.message}`);
      }
      if (generation === this.generation) this.timer = setTimeout(poll, 100);
    };
    await poll();
  }
}
