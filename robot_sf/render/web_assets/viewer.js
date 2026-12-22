import * as THREE from "https://unpkg.com/three@0.164.1/build/three.module.js";
let PresentationScene;

const root = document.querySelector("#viewer");
const hud = document.querySelector("#hud");
const timeline = document.querySelector("#timeline");
const markers = document.querySelector("#markers");

const scene = new THREE.Scene();
let colors;

const camera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 1000);
camera.up.set(0, 0, -1);
camera.position.set(0, 55, 0);
camera.lookAt(0, 0, 0);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
root.appendChild(renderer.domElement);

const world = new THREE.Group();
scene.add(world);
scene.add(new THREE.AmbientLight(0xffffff, 1));

let robot;
let egoPedestrian;
const pedestrianGroup = new THREE.Group();
const trajectory = new THREE.Group();
const rays = new THREE.Group();
world.add(pedestrianGroup, trajectory, rays);

let payload = null;
let currentFrame = 0;
let playing = true;
let lastFrameTime = 0;
// Presentation view state (issue #9369): `top-down` reproduces the existing
// overhead camera; `isometric` adds illustrative wall volumes built once per
// preset switch (never per frame). Toggled with V.
let activePreset = "top-down";
let wallVolumes = null;
let presentationLight = null;
let playStartWall = 0;
let playStartTime = 0;

fetch("./scene.json")
  .then((response) => response.json())
  .then(async (scenePayload) => {
    if (scenePayload.view || scenePayload.trace_viewer_version) {
      PresentationScene = await import("./components/presentation_scene/presentation_scene.js");
    }
    payload = scenePayload;
    colors = payload.colors;
    scene.background = new THREE.Color(colors.background);
    robot = makeAgent(colors.robot, 0.42);
    egoPedestrian = makeAgent(colors.pedestrian, 0.34);
    world.add(robot, egoPedestrian);
    buildStaticMap(scenePayload.map);
    timeline.max = Math.max(scenePayload.frames.length - 1, 0);
    applyViewPreset(PresentationScene?.viewPreset(payload) || "top-down");
    buildTimelineMarkers(scenePayload);
    drawFrame(0);
    animate();
  })
  .catch((error) => {
    hud.textContent = `Failed to load scene.json: ${error}`;
  });

timeline.addEventListener("input", () => {
  playing = false;
  drawFrame(Number(timeline.value));
  resyncClock();
});

window.addEventListener("keydown", (event) => {
  if (event.code === "Space") {
    event.preventDefault();
    playing = !playing;
    resyncClock();
  } else if (event.code === "KeyV" && PresentationScene && payload) {
    applyViewPreset(activePreset === "isometric" ? "top-down" : "isometric");
    drawFrame(currentFrame);
  }
});

window.addEventListener("resize", resize);
resize();

function buildStaticMap(map) {
  const origin = map.origin || [0, 0];
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(map.width, map.height),
    new THREE.MeshBasicMaterial({ color: colors.background })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(origin[0] + map.width / 2, -0.02, origin[1] + map.height / 2);
  world.add(floor);

  map.bounds.forEach((line) => world.add(makeLine(line, colors.gray)));
  map.obstacles.forEach((obstacle) => {
    obstacle.lines.forEach((line) => world.add(makeLine(line, colors.wall)));
  });
  addZones(map.robot_spawn_zones, colors.robot, "start");
  addZones(map.robot_goal_zones, colors.robot, "goal");
  addZones(map.ped_spawn_zones, colors.pedestrian, "start");
  addZones(map.ped_goal_zones, colors.pedestrian, "goal");
  addZones(map.ped_crowded_zones, colors.gray);
}

function bodyFill(color) {
  return color === colors.robot ? colors.robotFill : colors.pedestrianFill;
}

function addZones(zones, color, role) {
  zones.forEach((zone) => {
    if (!zone.length) return;
    const shape = new THREE.Shape(zone.map(([x, y]) => new THREE.Vector2(x, y)));
    const geometry = new THREE.ShapeGeometry(shape);
    if (!role) {
      const area = new THREE.Mesh(geometry,
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.28, side: THREE.DoubleSide }));
      area.rotation.x = -Math.PI / 2;
      world.add(area);
      return;
    }
    geometry.computeBoundingBox();
    const center = geometry.boundingBox.getCenter(new THREE.Vector3());
    for (const surface of [geometry, new THREE.PlaneGeometry(0.65, 0.65)]) {
      const mark = new THREE.Group();
      if (role === "start") {
        mark.add(new THREE.Mesh(surface, new THREE.MeshBasicMaterial({ color: bodyFill(color) })));
      }
      mark.add(new THREE.LineSegments(new THREE.EdgesGeometry(surface), new THREE.LineBasicMaterial({ color })));
      mark.rotation.x = -Math.PI / 2;
      if (surface !== geometry) mark.position.set(center.x, 0.02, center.y);
      world.add(mark);
    }
  });
}

function buildTimelineMarkers(scenePayload) {
  const numFrames = scenePayload.frames.length;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(numFrames, 2);
  canvas.height = 40;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  let hasMarkers = false;

  for (let i = 0; i < numFrames; i++) {
    const frame = scenePayload.frames[i];
    if (frame.event && i > 0 && frame.event !== scenePayload.frames[i - 1].event) {
      ctx.fillStyle = frame.event_color || colors.gray;
      ctx.fillRect(i, 0, 1, 40);
      hasMarkers = true;
    }
    if (frame.event_id) {
      ctx.fillStyle = colors.gray;
      ctx.fillRect(i, 30, 1, 4);
      hasMarkers = true;
    }
    if (frame.planner_action) {
      ctx.fillStyle = colors.robot;
      ctx.fillRect(i, 34, 1, 4);
      hasMarkers = true;
    }
  }

  const annotations = scenePayload.annotations || [];
  const annotationColors = [colors.gray, colors.wall];
  annotations.forEach((ann, idx) => {
    const [start, end] = annotationFrameRange(scenePayload, ann);
    if (start === null || end === null) return;
    const color = annotationColors[idx % annotationColors.length];
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.35;
    ctx.fillRect(start, 0, end - start + 1, 40);
    ctx.globalAlpha = 1.0;
    ctx.fillRect(start, 24, end - start + 1, 2);
    hasMarkers = true;
  });

  if (!hasMarkers) return;

  markers.style.backgroundImage = `url(${canvas.toDataURL()})`;
  markers.style.backgroundRepeat = "no-repeat";
  markers.style.backgroundSize = "100% 40px";

  const slider = document.querySelector("#timeline");
  slider.style.marginTop = "0";
  markers.style.display = "block";
}

// Source-time cursor (issue #9368): advance by recorded frame.time_s so
// irregular sources keep apparent speed. Falls back to legacy fixed-step
// playback when time_s is missing, non-finite, or non-monotonic, and says so
// in the HUD instead of presenting guessed seconds as authoritative.
function timingMode() {
  if (!payload || !payload.frames.length) return { mode: "unavailable" };
  let previous = null;
  for (const frame of payload.frames) {
    const time = frame.time_s;
    if (typeof time !== "number" || !Number.isFinite(time)) {
      return { mode: "legacy" };
    }
    if (previous !== null && time < previous) return { mode: "legacy" };
    previous = time;
  }
  return { mode: "source-time" };
}

function resyncClock() {
  lastFrameTime = performance.now();
  playStartWall = lastFrameTime;
  const frame = payload?.frames[currentFrame];
  playStartTime = frame && typeof frame.time_s === "number" ? frame.time_s : 0;
}

function frameIndexForTime(targetTime) {
  const frames = payload.frames;
  let selected = 0;
  for (let i = 0; i < frames.length; i++) {
    if (frames[i].time_s <= targetTime) selected = i;
    else break;
  }
  return selected;
}

function drawFrame(index) {
  if (!payload) return;
  currentFrame = Math.max(0, Math.min(index, payload.frames.length - 1));
  const frame = payload.frames[currentFrame];
  timeline.value = currentFrame;

  setAgent(robot, frame.robot);
  setAgent(egoPedestrian, frame.ego_pedestrian);
  syncPedestrianPool(frame.pedestrians || []);
  const trajectoryPoints = (payload.trajectory || []).slice(0, currentFrame + 1);
  const paths = [makePolyline(trajectoryPoints, colors.robot)];
  if (frame.planned_path?.length > 1) {
    const plan = makePolyline(frame.planned_path, colors.robot, true);
    plan.computeLineDistances();
    paths.push(plan);
  }
  replaceChildren(trajectory, paths);
  replaceChildren(rays, (frame.rays || []).map((ray) => makeLine([ray[0][0], ray[1][0], ray[0][1], ray[1][1]], colors.gray)));

  const parts = [];
  if (payload.source) parts.push(`src=${payload.source}`);
  const traceId = payload.trace_id || payload.episode_id || "";
  if (traceId) parts.push(`Trace ${traceId}`);
  if (payload.metadata?.source?.scenario_id) {
    parts.push(`scenario=${payload.metadata.source.scenario_id}`);
  }
  if (payload.metadata?.source?.planner_id) {
    parts.push(`planner=${payload.metadata.source.planner_id}`);
  }
  if (payload.metadata?.source?.seed !== undefined) {
    parts.push(`seed=${payload.metadata.source.seed}`);
  }
  if (payload.metadata?.diagnostic_only) {
    parts.push("[diagnostic-only]");
  }
  parts.push(`frame ${currentFrame + 1}/${payload.frames.length}`);
  parts.push(`step=${frame.timestep != null ? frame.timestep : currentFrame}`);
  if (frame.time_s != null) parts.push(`t=${frame.time_s.toFixed(2)}s`);
  parts.push(`view=${activePreset}`);
  if (activePreset === "isometric") {
    parts.push("height=symbolic (illustrative; geometry stays 2D)");
  }
  const clockMode = timingMode().mode;
  parts.push(clockMode === "source-time" ? "timing=source-time" : "timing=frame-index (legacy; time_s unavailable)");
  const identityMode = payload.fidelity?.identity?.mode || "slot-index";
  parts.push(`identity=${identityMode}`);
  const geometryMode = payload.fidelity?.geometry?.mode || "symbolic";
  parts.push(`geometry=${geometryMode}`);

  if (frame.event) parts.push(`event=${frame.event}`);
  if (frame.event_id) parts.push(`id=${frame.event_id}`);

  if (frame.planner_action) {
    const a = frame.planner_action;
    parts.push(`v=${a.linear_velocity.toFixed(3)} w=${a.angular_velocity.toFixed(3)}`);
  }

  const annotations = payload.annotations || [];
  const activeAnnotations = annotations.filter((ann) => {
    const step = frame.timestep != null ? frame.timestep : currentFrame;
    return step >= ann.anchor.frame_start && step <= ann.anchor.frame_end;
  });
  if (activeAnnotations.length > 0) {
    parts.push("");
    activeAnnotations.forEach((ann) => {
      parts.push(`[${ann.category}] ${ann.summary}`);
    });
  }

  hud.textContent = parts.join(" | ");
}

function annotationFrameRange(scenePayload, annotation) {
  const startStep = annotation.anchor.frame_start;
  const endStep = annotation.anchor.frame_end;
  const frames = scenePayload.frames;
  if (!frames.length) return [null, null];
  const firstStep = frames[0].timestep ?? 0;
  const lastStep = frames[frames.length - 1].timestep ?? frames.length - 1;
  if (endStep < firstStep || startStep > lastStep) return [null, null];
  let start = frames.findIndex((frame) => frame.timestep === startStep);
  let end = frames.findIndex((frame) => frame.timestep === endStep);
  if (start < 0) {
    start = frames.findIndex((frame) => (frame.timestep ?? 0) >= startStep);
  }
  if (end < 0) {
    end = frames.findIndex((frame) => (frame.timestep ?? 0) > endStep) - 1;
  }
  if (end === -2) end = frames.length - 1;
  if (start < 0 || end < start) return [null, null];
  return [start, end];
}

function animate() {
  requestAnimationFrame(animate);
  if (playing && payload?.frames.length > 1) {
    if (timingMode().mode === "source-time") {
      const now = performance.now();
      if (playStartWall === 0) resyncClock();
      const targetTime = playStartTime + (now - playStartWall) / 1000;
      const lastTime = payload.frames[payload.frames.length - 1].time_s;
      if (targetTime >= lastTime) {
        drawFrame(0);
        resyncClock();
      } else {
        drawFrame(frameIndexForTime(targetTime));
      }
    } else if (performance.now() - lastFrameTime >= 100) {
      lastFrameTime = performance.now();
      drawFrame((currentFrame + 1) % payload.frames.length);
    }
  }
  renderer.render(scene, camera);
  document.documentElement.dataset.traceViewerRendered = "true";
}

// Pedestrian mesh pool (issue #9368): meshes are reused across frames instead
// of disposed/recreated per frame. Recorded radii size the mesh; otherwise a
// symbolic radius is used and disclosed in the HUD. The heading indicator is
// shown only when the source recorded a heading — never a zero placeholder.
// Pool slots follow frame order and carry no persistent-identity promise.
const SYMBOLIC_PED_RADIUS = 0.24;

function pedRadius(ped) {
  const radius = ped.radius_m;
  if (typeof radius === "number" && Number.isFinite(radius) && radius > 0) {
    return radius;
  }
  return SYMBOLIC_PED_RADIUS;
}

function syncPedestrianPool(pedestrians) {
  const key = `${pedestrians.length}:${pedestrians.map((ped) => pedRadius(ped).toFixed(4)).join(",")}`;
  if (pedestrianGroup.userData.poolKey !== key) {
    replaceChildren(
      pedestrianGroup,
      pedestrians.map((ped) => makeAgent(colors.pedestrian, pedRadius(ped)))
    );
    pedestrianGroup.userData.poolKey = key;
  }
  pedestrianGroup.children.forEach((marker, index) => {
    const ped = pedestrians[index];
    if (!ped) {
      marker.visible = false;
      return;
    }
    const headingKnown =
      typeof ped.heading === "number" && Number.isFinite(ped.heading);
    setAgent(marker, { position: ped.position, heading: headingKnown ? ped.heading : 0 });
    if (marker.children.length > 1) marker.children[1].visible = headingKnown;
    marker.visible = true;
  });
}

function makeAgent(color, radius) {
  const group = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(radius, radius, 0.28, 24),
    new THREE.MeshBasicMaterial({ color: bodyFill(color) })
  );
  const outline = new THREE.LineSegments(new THREE.EdgesGeometry(body.geometry, 30), new THREE.LineBasicMaterial({ color }));
  const heading = new THREE.Mesh(
    new THREE.BoxGeometry(radius * 1.8, 0.08, 0.08),
    new THREE.MeshBasicMaterial({ color })
  );
  heading.position.set(radius, 0.15, 0);
  group.add(body, outline, heading);
  return group;
}

function setAgent(agent, pose) {
  agent.visible = Boolean(pose);
  if (!pose) return;
  agent.position.set(pose.position[0], 0.18, pose.position[1]);
  agent.rotation.y = -pose.heading;
}

function makeLine(line, color) {
  return makePolyline([[line[0], line[2]], [line[1], line[3]]], color);
}

function makePolyline(points, color, planned = false) {
  const geometry = new THREE.BufferGeometry().setFromPoints(
    points.map(([x, y]) => new THREE.Vector3(x, 0.05, y))
  );
  const material = planned
    ? new THREE.LineDashedMaterial({ color, dashSize: 0.5, gapSize: 0.18 })
    : new THREE.LineBasicMaterial({ color });
  return new THREE.Line(geometry, material);
}

function replaceChildren(group, children) {
  group.traverse((object) => {
    if (object === group) return;
    disposeObject(object);
  });
  group.clear();
  children.filter(Boolean).forEach((child) => group.add(child));
}

function disposeObject(object) {
  if (object.geometry) object.geometry.dispose();
  const materials = Array.isArray(object.material) ? object.material : [object.material];
  materials.filter(Boolean).forEach((material) => {
    if (material.map) material.map.dispose();
    material.dispose();
  });
}

function fitCamera(map) {
  const framing = frameMap(map);
  camera.up.set(0, 0, -1);
  camera.left = framing.centerX - framing.halfWidth;
  camera.right = framing.centerX + framing.halfWidth;
  camera.top = framing.halfHeight;
  camera.bottom = -framing.halfHeight;
  camera.position.set(
    framing.centerX,
    Math.max(map.width, map.height) * 2.1,
    framing.centerY
  );
  camera.lookAt(framing.centerX, 0, framing.centerY);
  camera.updateProjectionMatrix();
  return framing;
}

function frameMap(map) {
  const origin = map.origin || [0, 0];
  const width = root.clientWidth || window.innerWidth;
  const height = root.clientHeight || window.innerHeight;
  const aspect = width / Math.max(height, 1);
  const centerX = origin[0] + map.width / 2;
  const centerY = origin[1] + map.height / 2;
  const margin = 1.16;
  let halfWidth = (map.width * margin) / 2;
  let halfHeight = (map.height * margin) / 2;

  if (halfWidth / halfHeight > aspect) {
    halfHeight = halfWidth / aspect;
  } else {
    halfWidth = halfHeight * aspect;
  }
  return { centerX, centerY, halfWidth, halfHeight };
}

function applyViewPreset(preset) {
  activePreset = preset === "isometric" ? "isometric" : "top-down";
  if (wallVolumes) {
    wallVolumes.traverse((object) => {
      if (object === wallVolumes) return;
      disposeObject(object);
    });
    world.remove(wallVolumes);
    wallVolumes = null;
  }
  const framing = fitCamera(payload.map);
  if (activePreset !== "isometric" || !payload) return;
  if (!presentationLight) {
    presentationLight = new THREE.DirectionalLight(0xffffff, 0.85);
    presentationLight.position.set(20, 30, 10);
    scene.add(presentationLight);
  }
  wallVolumes = PresentationScene.buildWallVolumes(
    THREE,
    payload.map,
    PresentationScene.wallHeight(payload),
    colors.wall
  );
  world.add(wallVolumes);
  const span = Math.max(framing.halfWidth, framing.halfHeight) * 2;
  PresentationScene.poseIsometricCamera(
    camera,
    framing.centerX,
    framing.centerY,
    span
  );
}

function resize() {
  const width = root.clientWidth || window.innerWidth;
  const height = root.clientHeight || window.innerHeight;
  renderer.setSize(width, height);
  if (payload) applyViewPreset(activePreset);
}
