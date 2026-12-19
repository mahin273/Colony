import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { Sky } from "three/examples/jsm/objects/Sky.js";
import { Water } from "three/examples/jsm/objects/Water.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { useSimulationStore } from "../stores/simulationStore";
import type {
  AgentColorMode,
  GroupSummary,
  WorldAgent,
  WorldHazard,
  WorldObstacle,
  WorldPheromone,
  WorldResource,
  WorldTerritory,
} from "../types/simulation";
import { CITY_GROUND_HEIGHT, WATER_LEVEL, cityZoneBounds, terrainSampleAt, terrainSurfaceY } from "./terrain";
import { CityAndOceanProps } from "./CityAndVehicles";
import { createWaterNormalsTexture } from "./textures";

const MAX_AGENT_INSTANCES = 512;
const MAX_RESOURCE_INSTANCES = 256;
const MAX_PHEROMONE_INSTANCES = 256;

const ACTION_COLORS = [
  "#38bdf8", // 0 SEEK_FOOD
  "#f472b6", // 1 SEEK_HEAVY
  "#a78bfa", // 2 EXPLORE
  "#ef4444", // 3 FLEE
  "#64748b", // 4 REST
  "#34d399", // 5 JOIN_GROUP
  "#fb923c", // 6 LEAVE_GROUP
  "#facc15", // 7 SHARE
  "#2dd4bf", // 8 FOLLOW_TRAIL
];

function buildCartoonAgentGeometries(): {
  suitGeo: THREE.BufferGeometry;
  headGeo: THREE.BufferGeometry;
  detailGeo: THREE.BufferGeometry;
} {
  const partsSuit: THREE.BufferGeometry[] = [];
  const addSuit = (g: THREE.BufferGeometry, x: number, y: number, z: number, rz = 0) => {
    const geom = g.index ? g.toNonIndexed() : g;
    if (rz !== 0) geom.rotateZ(rz);
    geom.translate(x, y, z);
    partsSuit.push(geom);
  };

  // Chibi cartoon outfit: rounded torso, arms, legs, backpack, and top cap
  addSuit(new THREE.CapsuleGeometry(0.42, 0.52, 4, 10), 0, 0.08, 0);
  addSuit(new THREE.CapsuleGeometry(0.145, 0.36, 4, 8), -0.21, -0.56, 0);
  addSuit(new THREE.CapsuleGeometry(0.145, 0.36, 4, 8), 0.21, -0.56, 0);
  addSuit(new THREE.CapsuleGeometry(0.125, 0.40, 4, 8), -0.56, 0.14, 0, -0.35);
  addSuit(new THREE.CapsuleGeometry(0.125, 0.40, 4, 8), 0.56, 0.14, 0, 0.35);
  addSuit(new THREE.BoxGeometry(0.50, 0.52, 0.26), 0, 0.12, -0.42);
  addSuit(
    new THREE.SphereGeometry(0.59, 12, 8, 0, Math.PI * 2, 0, Math.PI * 0.48),
    0,
    0.94,
    0,
  );
  // Small brim at front of cap so facing direction reads clearly from overhead
  addSuit(new THREE.CylinderGeometry(0.46, 0.50, 0.07, 10, 1, false, -0.9, 1.8), 0, 0.99, 0.16);

  const headParts: THREE.BufferGeometry[] = [];
  const headMain = new THREE.SphereGeometry(0.54, 14, 10).toNonIndexed();
  headMain.translate(0, 0.92, 0);
  headParts.push(headMain);
  for (const sx of [-0.52, 0.52]) {
    const ear = new THREE.SphereGeometry(0.13, 8, 6).toNonIndexed();
    ear.translate(sx, 0.90, 0);
    headParts.push(ear);
  }

  const detailParts: THREE.BufferGeometry[] = [];
  for (const sx of [-0.19, 0.19]) {
    const eye = new THREE.SphereGeometry(0.088, 8, 6).toNonIndexed();
    eye.translate(sx, 0.92, 0.47);
    detailParts.push(eye);
    const boot = new THREE.SphereGeometry(0.16, 8, 6).toNonIndexed();
    boot.scale(1.0, 0.72, 1.35);
    boot.translate(sx * 1.1, -0.82, 0.06);
    detailParts.push(boot);
  }

  const suitGeo = mergeGeometries(partsSuit, false)!;
  const headGeo = mergeGeometries(headParts, false)!;
  const detailGeo = mergeGeometries(detailParts, false)!;
  for (const g of partsSuit) g.dispose();
  for (const g of headParts) g.dispose();
  for (const g of detailParts) g.dispose();
  return { suitGeo, headGeo, detailGeo };
}

function AgentsMesh({
  agents,
  colorMode,
  worldSize,
  seed,
  trueAltitude,
  showTerrain,
  selectedAgentId,
  onSelectAgent,
}: {
  agents: WorldAgent[];
  colorMode: AgentColorMode;
  worldSize: [number, number, number];
  seed: number;
  trueAltitude: boolean;
  showTerrain: boolean;
  selectedAgentId: number | null;
  onSelectAgent: (id: number) => void;
}) {
  const suitRef = useRef<THREE.InstancedMesh>(null);
  const headRef = useRef<THREE.InstancedMesh>(null);
  const detailRef = useRef<THREE.InstancedMesh>(null);
  const facingRef = useRef<Map<number, { x: number; y: number; yaw: number }>>(new Map());
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const color = useMemo(() => new THREE.Color(), []);
  const { suitGeo, headGeo, detailGeo } = useMemo(() => buildCartoonAgentGeometries(), []);

  useEffect(() => {
    return () => {
      suitGeo.dispose();
      headGeo.dispose();
      detailGeo.dispose();
    };
  }, [suitGeo, headGeo, detailGeo]);

  useEffect(() => {
    const suit = suitRef.current;
    const head = headRef.current;
    const detail = detailRef.current;
    if (!suit || !head || !detail) return;

    const count = Math.min(agents.length, MAX_AGENT_INSTANCES);
    suit.count = count;
    head.count = count;
    detail.count = count;
    const seenIds = new Set<number>();

    const [sx, sy, sz] = worldSize;
    for (let i = 0; i < count; i++) {
      const a = agents[i];
      seenIds.add(a.id);
      const prev = facingRef.current.get(a.id);
      let yaw = prev?.yaw ?? ((a.id * 1.37) % (Math.PI * 2));
      if (prev) {
        const dx = a.x - prev.x;
        const dy = a.y - prev.y;
        if (dx * dx + dy * dy > 0.04) {
          yaw = Math.atan2(dx, dy);
        }
      }
      facingRef.current.set(a.id, { x: a.x, y: a.y, yaw });

      const energyRatio = Math.max(0.35, Math.min(1.4, a.energy / 100));
      const isSelected = a.id === selectedAgentId;
      const scale = (5.4 + energyRatio * 2.2) * (isSelected ? 1.45 : 1.0);
      const baseY = showTerrain
        ? (trueAltitude ? a.z : Math.max(a.z, terrainSurfaceY(a.x, a.y, sx, sy, seed))) + 0.94 * scale
        : (trueAltitude ? a.z : 0) + 0.94 * scale;

      dummy.position.set(a.x, baseY, a.y);
      dummy.rotation.set(0, yaw, a.action === 4 ? 0.08 : 0);
      dummy.scale.setScalar(scale);
      dummy.updateMatrix();
      suit.setMatrixAt(i, dummy.matrix);
      head.setMatrixAt(i, dummy.matrix);
      detail.setMatrixAt(i, dummy.matrix);

      if (isSelected) {
        color.set("#ffffff");
      } else if (colorMode === "lineage") {
        const altLight = 0.44 + 0.24 * Math.min(1, Math.max(0, a.z / Math.max(1, sz)));
        color.setHSL(a.hue, 0.80, altLight);
      } else if (colorMode === "group") {
        if (a.group_id >= 0) {
          color.setHSL(((a.group_id * 0.6180339) % 1.0), 0.8, 0.56);
        } else {
          color.set("#64748b");
        }
      } else {
        color.set(ACTION_COLORS[a.action] ?? "#a78bfa");
      }
      suit.setColorAt(i, color);
    }

    if (facingRef.current.size > count * 2) {
      for (const key of facingRef.current.keys()) {
        if (!seenIds.has(key)) facingRef.current.delete(key);
      }
    }

    suit.instanceMatrix.needsUpdate = true;
    head.instanceMatrix.needsUpdate = true;
    detail.instanceMatrix.needsUpdate = true;
    if (suit.instanceColor) suit.instanceColor.needsUpdate = true;
  }, [agents, colorMode, worldSize, seed, trueAltitude, showTerrain, selectedAgentId, dummy, color]);

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.instanceId !== undefined && e.instanceId < agents.length) {
      onSelectAgent(agents[e.instanceId].id);
    }
  };

  return (
    <group>
      <instancedMesh
        ref={suitRef}
        args={[suitGeo, undefined, MAX_AGENT_INSTANCES]}
        onClick={handleClick}
        castShadow
      >
        <meshToonMaterial />
      </instancedMesh>
      <instancedMesh
        ref={headRef}
        args={[headGeo, undefined, MAX_AGENT_INSTANCES]}
        onClick={handleClick}
        castShadow
      >
        <meshToonMaterial color="#ffedd5" />
      </instancedMesh>
      <instancedMesh
        ref={detailRef}
        args={[detailGeo, undefined, MAX_AGENT_INSTANCES]}
        onClick={handleClick}
      >
        <meshBasicMaterial color="#0f172a" />
      </instancedMesh>
    </group>
  );
}

function ShadowsMesh({
  agents,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  agents: WorldAgent[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const [sx, sy] = worldSize;
    const count = Math.min(agents.length, MAX_AGENT_INSTANCES);
    mesh.count = count;
    for (let i = 0; i < count; i++) {
      const a = agents[i];
      const surf = showTerrain ? terrainSurfaceY(a.x, a.y, sx, sy, seed) : 0;
      const groundY = surf + 0.35;
      dummy.position.set(a.x, groundY, a.y);
      dummy.rotation.set(-Math.PI / 2, 0, 0);
      const heightAbove = Math.max(0, a.z - surf);
      const shrink = Math.max(0.45, 1.0 - heightAbove / 220);
      dummy.scale.setScalar(4.4 * shrink);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [agents, worldSize, seed, showTerrain, trueAltitude, dummy]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, MAX_AGENT_INSTANCES]}>
      <circleGeometry args={[1, 10]} />
      <meshBasicMaterial color="#000000" transparent opacity={0.35} />
    </instancedMesh>
  );
}

const SUN_DIR = new THREE.Vector3(-0.45, 0.48, 0.55).normalize();

function AtmosphericSky({ radius }: { radius: number }) {
  const { gl, scene } = useThree();
  const skyObj = useMemo(() => {
    const s = new Sky();
    s.scale.setScalar(radius * 2.2);
    const u = s.material.uniforms;
    u.turbidity.value = 1.85;
    u.rayleigh.value = 0.92;
    u.mieCoefficient.value = 0.0020;
    u.mieDirectionalG.value = 0.80;
    u.sunPosition.value.copy(SUN_DIR).multiplyScalar(radius);
    return s;
  }, [radius]);

  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const envScene = new THREE.Scene();
    const skyForEnv = new Sky();
    skyForEnv.scale.setScalar(500);
    const eu = skyForEnv.material.uniforms;
    eu.turbidity.value = 1.85;
    eu.rayleigh.value = 0.92;
    eu.mieCoefficient.value = 0.0020;
    eu.mieDirectionalG.value = 0.80;
    eu.sunPosition.value.copy(SUN_DIR).multiplyScalar(200);
    envScene.add(skyForEnv);

    const rt = pmrem.fromScene(envScene, 0.035);
    const prevEnv = scene.environment;
    scene.environment = rt.texture;

    skyForEnv.geometry.dispose();
    skyForEnv.material.dispose();
    pmrem.dispose();

    return () => {
      scene.environment = prevEnv;
      rt.dispose();
      skyObj.geometry.dispose();
      skyObj.material.dispose();
    };
  }, [gl, scene, skyObj]);

  return <primitive object={skyObj} />;
}

function PostProcessingPipeline() {
  const { gl, scene, camera, size } = useThree();

  const { composer, bloomPass } = useMemo(() => {
    const target = new THREE.WebGLRenderTarget(
      Math.max(1, size.width),
      Math.max(1, size.height),
      { type: THREE.HalfFloatType, samples: 4 },
    );
    const comp = new EffectComposer(gl, target);
    const renderPass = new RenderPass(scene, camera);
    const bloom = new UnrealBloomPass(
      new THREE.Vector2(size.width, size.height),
      0.22,
      0.40,
      0.96,
    );
    const outputPass = new OutputPass();
    comp.addPass(renderPass);
    comp.addPass(bloom);
    comp.addPass(outputPass);
    return { composer: comp, bloomPass: bloom };
  }, [gl, scene, camera]);

  useEffect(() => {
    composer.setSize(size.width, size.height);
    composer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    bloomPass.resolution.set(size.width, size.height);
  }, [composer, bloomPass, size.width, size.height]);

  useEffect(() => {
    return () => {
      composer.dispose();
    };
  }, [composer]);

  useFrame(() => {
    composer.render();
  }, 1);

  return null;
}

function buildPalmGeometry(): { trunkGeo: THREE.BufferGeometry; frondGeo: THREE.BufferGeometry } {
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0.22, 1.2, 0.08),
    new THREE.Vector3(0.42, 2.5, 0.14),
    new THREE.Vector3(0.32, 3.6, 0.1),
  ]);
  const trunkGeo = new THREE.TubeGeometry(curve, 7, 0.16, 6, false).toNonIndexed();

  const fronds: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 6; i++) {
    const yaw = (i / 6) * Math.PI * 2;
    const f = new THREE.ConeGeometry(0.48, 2.4, 4).toNonIndexed();
    f.scale(1.0, 1.0, 0.18);
    f.rotateX(Math.PI * 0.62);
    f.translate(0, -0.3, 1.15);
    f.rotateY(yaw);
    f.translate(0.32, 3.6, 0.1);
    fronds.push(f);
  }
  const frondGeo = mergeGeometries(fronds, false)!;
  for (const f of fronds) f.dispose();
  return { trunkGeo, frondGeo };
}

function CloudLayers({ worldSize }: { worldSize: [number, number, number] }) {
  const [sx, sy] = worldSize;
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const { cloudGeo, seeds } = useMemo(() => {
    const p1 = new THREE.IcosahedronGeometry(1.0, 1).toNonIndexed();
    p1.scale(2.6, 0.72, 1.5);
    const p2 = new THREE.IcosahedronGeometry(0.75, 1).toNonIndexed();
    p2.scale(1.9, 0.65, 1.2);
    p2.translate(1.8, -0.15, 0.3);
    const p3 = new THREE.IcosahedronGeometry(0.7, 1).toNonIndexed();
    p3.scale(1.7, 0.6, 1.15);
    p3.translate(-1.7, -0.18, -0.2);
    const geo = mergeGeometries([p1, p2, p3], false)!;
    p1.dispose();
    p2.dispose();
    p3.dispose();

    const list = Array.from({ length: 34 }, (_, i) => {
      const h1 = Math.abs(Math.sin(i * 19.7 + 1.3) * 43758.5) % 1;
      const h2 = Math.abs(Math.sin(i * 73.1 + 4.2) * 29713.1) % 1;
      const h3 = Math.abs(Math.sin(i * 41.9 + 7.5) * 19417.3) % 1;
      return {
        x: (h1 - 0.1) * sx * 1.4,
        y: 520 + h3 * 220,
        z: (h2 - 0.1) * sy * 1.4,
        s: 65 + h3 * 75,
        speed: 8 + h1 * 10,
        yaw: h2 * Math.PI * 2,
      };
    });
    return { cloudGeo: geo, seeds: list };
  }, [sx, sy]);

  useFrame(({ clock }) => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const t = clock.getElapsedTime();
    const wrapW = sx * 1.8;
    mesh.count = seeds.length;
    seeds.forEach((c, i) => {
      const px = (((c.x + t * c.speed) % wrapW) + wrapW) % wrapW - sx * 0.4;
      dummy.position.set(px, c.y, c.z);
      dummy.rotation.set(0, c.yaw, 0);
      dummy.scale.setScalar(c.s);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
  });

  useEffect(() => () => cloudGeo.dispose(), [cloudGeo]);

  return (
    <instancedMesh ref={meshRef} args={[cloudGeo, undefined, 34]}>
      <meshStandardMaterial
        color="#f1f5f9"
        roughness={0.95}
        metalness={0.0}
        transparent
        opacity={0.72}
        depthWrite={false}
      />
    </instancedMesh>
  );
}

function AmbientIslandScenery({
  worldSize,
  seed,
  cityEnabled,
}: {
  worldSize: [number, number, number];
  seed: number;
  cityEnabled: boolean;
}) {
  const [sx, sy] = worldSize;
  const treeRef = useRef<THREE.InstancedMesh>(null);
  const palmTrunkRef = useRef<THREE.InstancedMesh>(null);
  const palmCrownRef = useRef<THREE.InstancedMesh>(null);
  const rockRef = useRef<THREE.InstancedMesh>(null);

  const { treeGeo, palmTrunkGeo, palmFrondGeo, rockGeo, trees, palms, rocks } = useMemo(() => {
    // Richer 3-cluster broadleaf/cypress canopy
    const f1 = new THREE.DodecahedronGeometry(0.95, 1).toNonIndexed();
    f1.scale(1.0, 1.45, 1.0);
    f1.translate(0, 1.8, 0);
    const f2 = new THREE.DodecahedronGeometry(0.75, 1).toNonIndexed();
    f2.translate(0.45, 1.45, 0.28);
    const f3 = new THREE.DodecahedronGeometry(0.68, 1).toNonIndexed();
    f3.translate(-0.42, 1.35, -0.22);
    const tGeo = mergeGeometries([f1, f2, f3], false)!;
    f1.dispose();
    f2.dispose();
    f3.dispose();

    const { trunkGeo, frondGeo } = buildPalmGeometry();
    const rGeo = new THREE.DodecahedronGeometry(1.0, 0).toNonIndexed();
    rGeo.scale(1.3, 0.75, 1.1);

    const { cx, cy, half } = cityZoneBounds(sx, sy);
    const cityPad = half + 95;
    const tList: { x: number; y: number; z: number; s: number; rot: number; tint: string }[] = [];
    const pList: { x: number; y: number; z: number; s: number; rot: number }[] = [];
    const rList: { x: number; y: number; z: number; s: number; rot: number }[] = [];

    for (let i = 0; i < 2800; i++) {
      const h1 = Math.sin(i * 12.9898 + seed * 0.17) * 43758.5453;
      const h2 = Math.sin(i * 78.233 + seed * 0.31) * 29713.1927;
      const h3 = Math.sin(i * 45.164 + seed * 0.53) * 19417.3711;
      const u = h1 - Math.floor(h1);
      const v = h2 - Math.floor(h2);
      const w = h3 - Math.floor(h3);

      const wx = (0.05 + u * 0.90) * sx;
      const wz = (0.05 + v * 0.90) * sy;
      if (cityEnabled && Math.abs(wx - cx) < cityPad && Math.abs(wz - cy) < cityPad) {
        continue;
      }
      const samp = terrainSampleAt(wx, wz, sx, sy, seed, false);
      if (samp.height < WATER_LEVEL + 1.8) continue;

      if (samp.height < WATER_LEVEL + 13.5 && pList.length < 360) {
        pList.push({
          x: wx,
          y: samp.height,
          z: wz,
          s: 6.8 + w * 4.8,
          rot: w * Math.PI * 2,
        });
      } else if (samp.height < 64 && tList.length < 850) {
        tList.push({
          x: wx,
          y: samp.height,
          z: wz,
          s: 6.8 + w * 7.2,
          rot: w * Math.PI * 2,
          tint: w > 0.65 ? "#4d6b3c" : w > 0.3 ? "#5f7a44" : "#3f5f35",
        });
      } else if (samp.height >= 45 && rList.length < 240) {
        rList.push({
          x: wx,
          y: samp.height - 0.5,
          z: wz,
          s: 5.5 + w * 8.5,
          rot: w * Math.PI * 2,
        });
      }
    }

    // Palm-lined California beach boulevard & Santa Monica central avenue palms
    if (cityEnabled) {
      for (let i = 0; i < 20 && pList.length < 400; i++) {
        const z = cy - half + (i / 19) * half * 2;
        pList.push({
          x: cx - half - 42,
          y: CITY_GROUND_HEIGHT + 0.1,
          z,
          s: 9.2,
          rot: (i * 1.1) % (Math.PI * 2),
        });
      }
      for (let i = 0; i < 16 && pList.length < 420; i++) {
        const z = cy - half + (i / 15) * half * 2;
        pList.push({
          x: cx + 28,
          y: CITY_GROUND_HEIGHT + 0.1,
          z,
          s: 8.6,
          rot: (i * 1.7) % (Math.PI * 2),
        });
      }
    }

    return {
      treeGeo: tGeo,
      palmTrunkGeo: trunkGeo,
      palmFrondGeo: frondGeo,
      rockGeo: rGeo,
      trees: tList,
      palms: pList,
      rocks: rList,
    };
  }, [sx, sy, seed, cityEnabled]);

  useEffect(() => {
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    if (treeRef.current) {
      treeRef.current.count = trees.length;
      trees.forEach((t, i) => {
        dummy.position.set(t.x, t.y, t.z);
        dummy.rotation.set(0, t.rot, 0);
        dummy.scale.setScalar(t.s);
        dummy.updateMatrix();
        treeRef.current!.setMatrixAt(i, dummy.matrix);
        col.set(t.tint);
        treeRef.current!.setColorAt(i, col);
      });
      treeRef.current.instanceMatrix.needsUpdate = true;
      if (treeRef.current.instanceColor) treeRef.current.instanceColor.needsUpdate = true;
    }
    if (palmTrunkRef.current && palmCrownRef.current) {
      palmTrunkRef.current.count = palms.length;
      palmCrownRef.current.count = palms.length;
      palms.forEach((p, i) => {
        dummy.position.set(p.x, p.y, p.z);
        dummy.rotation.set(0, p.rot, 0);
        dummy.scale.setScalar(p.s);
        dummy.updateMatrix();
        palmTrunkRef.current!.setMatrixAt(i, dummy.matrix);
        palmCrownRef.current!.setMatrixAt(i, dummy.matrix);
      });
      palmTrunkRef.current.instanceMatrix.needsUpdate = true;
      palmCrownRef.current.instanceMatrix.needsUpdate = true;
    }
    if (rockRef.current) {
      rockRef.current.count = rocks.length;
      rocks.forEach((r, i) => {
        dummy.position.set(r.x, r.y, r.z);
        dummy.rotation.set(r.rot * 0.3, r.rot, 0);
        dummy.scale.setScalar(r.s);
        dummy.updateMatrix();
        rockRef.current!.setMatrixAt(i, dummy.matrix);
      });
      rockRef.current.instanceMatrix.needsUpdate = true;
    }
  }, [trees, palms, rocks]);

  useEffect(() => {
    return () => {
      treeGeo.dispose();
      palmTrunkGeo.dispose();
      palmFrondGeo.dispose();
      rockGeo.dispose();
    };
  }, [treeGeo, palmTrunkGeo, palmFrondGeo, rockGeo]);

  return (
    <group>
      <instancedMesh ref={treeRef} args={[treeGeo, undefined, 1000]} castShadow receiveShadow>
        <meshStandardMaterial roughness={0.88} />
      </instancedMesh>
      <instancedMesh ref={palmTrunkRef} args={[palmTrunkGeo, undefined, 420]} castShadow>
        <meshStandardMaterial color="#8c6747" roughness={0.9} />
      </instancedMesh>
      <instancedMesh ref={palmCrownRef} args={[palmFrondGeo, undefined, 420]} castShadow>
        <meshStandardMaterial color="#4d7c3f" roughness={0.78} side={THREE.DoubleSide} />
      </instancedMesh>
      <instancedMesh ref={rockRef} args={[rockGeo, undefined, 240]} castShadow receiveShadow>
        <meshStandardMaterial color="#8c7760" flatShading roughness={0.92} />
      </instancedMesh>
    </group>
  );
}

function MapTerrain({
  size,
  seed,
  cityEnabled,
}: {
  size: [number, number, number];
  seed: number;
  cityEnabled: boolean;
}) {
  const [sx, sy] = size;
  const waterNormals = useMemo(() => createWaterNormalsTexture(), []);
  const timeUniform = useMemo(() => ({ value: 0 }), []);

  const { terrainGeo, terrainMat, oceanWater } = useMemo(() => {
    const seg = 208;
    const geo = new THREE.PlaneGeometry(sx, sy, seg, seg);
    geo.rotateX(-Math.PI / 2);

    const posAttr = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(posAttr.count * 3);

    for (let i = 0; i < posAttr.count; i++) {
      const vx = posAttr.getX(i);
      const vz = posAttr.getZ(i);
      const wx = vx + sx * 0.5;
      const wy = vz + sy * 0.5;
      const sample = terrainSampleAt(wx, wy, sx, sy, seed, cityEnabled);

      posAttr.setY(i, sample.height);
      // Convert sRGB biome colors -> linear RGB so Three.js PBR doesn't blow out golden hills to white
      colors[i * 3] = Math.pow(sample.rgb[0] / 255, 2.2);
      colors[i * 3 + 1] = Math.pow(sample.rgb[1] / 255, 2.2);
      colors[i * 3 + 2] = Math.pow(sample.rgb[2] / 255, 2.2);
    }

    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();

    // Per-pixel GLSL terrain detail, cliff strata, sand grain & animated coastline surf
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.04,
    });
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uWaterLevel = { value: WATER_LEVEL };
      shader.uniforms.uTime = timeUniform;
      shader.vertexShader = shader.vertexShader
        .replace(
          "#include <common>",
          `#include <common>
           varying vec3 vTerrainWorldPos;
           varying vec3 vTerrainWorldNorm;`,
        )
        .replace(
          "#include <worldpos_vertex>",
          `#include <worldpos_vertex>
           vTerrainWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
           vTerrainWorldNorm = normalize(mat3(modelMatrix) * objectNormal);`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          "#include <common>",
          `#include <common>
           uniform float uWaterLevel;
           uniform float uTime;
           varying vec3 vTerrainWorldPos;
           varying vec3 vTerrainWorldNorm;

           float terrainHash(vec2 p) {
             return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
           }
           float terrainNoise(vec2 p) {
             vec2 i = floor(p);
             vec2 f = fract(p);
             vec2 u = f * f * (3.0 - 2.0 * f);
             return mix(
               mix(terrainHash(i), terrainHash(i + vec2(1.0, 0.0)), u.x),
               mix(terrainHash(i + vec2(0.0, 1.0)), terrainHash(i + vec2(1.0, 1.0)), u.x),
               u.y
             );
           }`,
        )
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
           float fine = terrainNoise(vTerrainWorldPos.xz * 0.045) * 0.6 +
                        terrainNoise(vTerrainWorldPos.xz * 0.16) * 0.4;
           float slope = 1.0 - clamp(abs(vTerrainWorldNorm.y), 0.0, 1.0);
           // Crisp stratified California terracotta sandstone rock on steep canyons
           float cliffBlend = smoothstep(0.18, 0.42, slope);
           float strata = 0.86 + 0.28 * sin(vTerrainWorldPos.y * 0.55 + fine * 3.0);
           vec3 cliffColor = vec3(0.28, 0.18, 0.10) * strata;
           diffuseColor.rgb = mix(diffuseColor.rgb * (0.88 + fine * 0.24), cliffColor, cliffBlend * 0.82);

           // Sunlit golden California sand beach & crisp white Pacific surf
           float aboveSea = vTerrainWorldPos.y - uWaterLevel;
           if (aboveSea > -0.6 && aboveSea < 4.2) {
             float sandMix = (1.0 - smoothstep(1.5, 4.2, aboveSea)) * (1.0 - cliffBlend);
             vec3 sandCol = vec3(0.68, 0.52, 0.28) * (0.90 + fine * 0.20);
             diffuseColor.rgb = mix(diffuseColor.rgb, sandCol, sandMix * 0.74);
             float wave = 0.5 + 0.5 * sin(aboveSea * 8.0 - uTime * 2.4 + fine * 4.0);
             float foam = smoothstep(0.85, -0.35, aboveSea) * step(0.55, wave);
             diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.88, 0.94, 1.0), foam * 0.65);
           }`,
        )
        .replace(
          "#include <normal_fragment_maps>",
          `#include <normal_fragment_maps>
           float hC = terrainNoise(vTerrainWorldPos.xz * 0.09);
           float hX = terrainNoise((vTerrainWorldPos.xz + vec2(0.8, 0.0)) * 0.09);
           float hZ = terrainNoise((vTerrainWorldPos.xz + vec2(0.0, 0.8)) * 0.09);
           float bumpStrength = mix(0.22, 0.72, smoothstep(0.18, 0.45, 1.0 - clamp(abs(vTerrainWorldNorm.y), 0.0, 1.0)));
           vec3 wPerturb = vec3((hC - hX) * bumpStrength, 0.0, (hC - hZ) * bumpStrength);
           normal = normalize(normal + (viewMatrix * vec4(wPerturb, 0.0)).xyz);`,
        );
    };

    const wGeo = new THREE.PlaneGeometry(sx * 4.2, sy * 4.2);
    const ocean = new Water(wGeo, {
      textureWidth: 512,
      textureHeight: 512,
      waterNormals,
      sunDirection: SUN_DIR,
      sunColor: 0xffd28a,
      waterColor: 0x00507c,
      distortionScale: 3.1,
      fog: true,
    });
    ocean.rotation.x = -Math.PI / 2;
    ocean.position.set(sx / 2, WATER_LEVEL, sy / 2);

    return { terrainGeo: geo, terrainMat: mat, oceanWater: ocean };
  }, [sx, sy, seed, cityEnabled, waterNormals, timeUniform]);

  useFrame((_, delta) => {
    timeUniform.value += delta;
    const u = oceanWater.material.uniforms;
    if (u?.time) u.time.value += delta * 0.55;
  });

  useEffect(() => {
    return () => {
      terrainGeo.dispose();
      terrainMat.dispose();
      oceanWater.geometry.dispose();
      oceanWater.material.dispose();
      waterNormals.dispose();
    };
  }, [terrainGeo, terrainMat, oceanWater, waterNormals]);

  return (
    <group>
      <mesh geometry={terrainGeo} material={terrainMat} position={[sx / 2, 0, sy / 2]} receiveShadow />
      <primitive object={oceanWater} />
    </group>
  );
}

function buildResourceLandmarkGeometries(): {
  treeCanopyGeo: THREE.BufferGeometry;
  treeTrunkGeo: THREE.BufferGeometry;
  crystalGeo: THREE.BufferGeometry;
  shrineBaseGeo: THREE.BufferGeometry;
  shrineCrystalGeo: THREE.BufferGeometry;
} {
  const c1 = new THREE.ConeGeometry(0.96, 1.32, 8).toNonIndexed();
  c1.translate(0, 0.72, 0);
  const c2 = new THREE.ConeGeometry(0.75, 1.12, 8).toNonIndexed();
  c2.translate(0, 1.38, 0);
  const c3 = new THREE.ConeGeometry(0.48, 0.85, 8).toNonIndexed();
  c3.translate(0, 1.98, 0);
  const treeCanopyGeo = mergeGeometries([c1, c2, c3], false)!;
  c1.dispose();
  c2.dispose();
  c3.dispose();

  const treeTrunkGeo = new THREE.CylinderGeometry(0.18, 0.28, 0.78, 7);
  treeTrunkGeo.translate(0, 0.05, 0);

  const cr1 = new THREE.ConeGeometry(0.45, 1.55, 6).toNonIndexed();
  cr1.translate(0, 0.58, 0);
  const cr2 = new THREE.ConeGeometry(0.30, 1.05, 6).toNonIndexed();
  cr2.rotateZ(-0.45);
  cr2.translate(0.36, 0.4, 0.12);
  const cr3 = new THREE.ConeGeometry(0.28, 0.92, 6).toNonIndexed();
  cr3.rotateZ(0.42);
  cr3.rotateX(0.3);
  cr3.translate(-0.32, 0.36, -0.15);
  const crystalGeo = mergeGeometries([cr1, cr2, cr3], false)!;
  cr1.dispose();
  cr2.dispose();
  cr3.dispose();

  const b1 = new THREE.CylinderGeometry(0.88, 1.06, 0.42, 8).toNonIndexed();
  b1.translate(0, -0.18, 0);
  const b2 = new THREE.CylinderGeometry(0.60, 0.74, 0.36, 8).toNonIndexed();
  b2.translate(0, 0.18, 0);
  const shrineBaseGeo = mergeGeometries([b1, b2], false)!;
  b1.dispose();
  b2.dispose();

  const shrineCrystalGeo = new THREE.OctahedronGeometry(0.62, 0);
  shrineCrystalGeo.scale(0.82, 1.6, 0.82);
  shrineCrystalGeo.translate(0, 1.18, 0);

  return { treeCanopyGeo, treeTrunkGeo, crystalGeo, shrineBaseGeo, shrineCrystalGeo };
}

function ResourcesMesh({
  resources,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  resources: WorldResource[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const canopyRef = useRef<THREE.InstancedMesh>(null);
  const trunkRef = useRef<THREE.InstancedMesh>(null);
  const crystalRef = useRef<THREE.InstancedMesh>(null);
  const shrineBaseRef = useRef<THREE.InstancedMesh>(null);
  const shrineCoreRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const { treeCanopyGeo, treeTrunkGeo, crystalGeo, shrineBaseGeo, shrineCrystalGeo } = useMemo(
    () => buildResourceLandmarkGeometries(),
    [],
  );

  useEffect(() => {
    return () => {
      treeCanopyGeo.dispose();
      treeTrunkGeo.dispose();
      crystalGeo.dispose();
      shrineBaseGeo.dispose();
      shrineCrystalGeo.dispose();
    };
  }, [treeCanopyGeo, treeTrunkGeo, crystalGeo, shrineBaseGeo, shrineCrystalGeo]);

  useEffect(() => {
    const canopy = canopyRef.current;
    const trunk = trunkRef.current;
    const crystal = crystalRef.current;
    const sBase = shrineBaseRef.current;
    const sCore = shrineCoreRef.current;
    if (!canopy || !trunk || !crystal || !sBase || !sCore) return;

    const [sx, sy] = worldSize;
    let treeCount = 0;
    let rareCount = 0;
    let heavyCount = 0;

    for (let i = 0; i < Math.min(resources.length, MAX_RESOURCE_INSTANCES); i++) {
      const r = resources[i];
      const fill = r.max_capacity > 0 ? Math.max(0.2, r.quantity / r.max_capacity) : 0.5;
      const yaw = (r.id * 1.91) % (Math.PI * 2);
      const surfaceY = showTerrain ? Math.max(r.z, terrainSurfaceY(r.x, r.y, sx, sy, seed)) : r.z;
      dummy.rotation.set(0, yaw, 0);

      if (r.type === 0) {
        const sc = 7.5 * (0.45 + 0.55 * fill);
        dummy.position.set(r.x, surfaceY + (trueAltitude ? 0 : 0.32 * sc), r.y);
        dummy.scale.setScalar(sc);
        dummy.updateMatrix();
        canopy.setMatrixAt(treeCount, dummy.matrix);
        trunk.setMatrixAt(treeCount, dummy.matrix);
        treeCount++;
      } else if (r.type === 1) {
        const sc = 8.5 * (0.45 + 0.55 * fill);
        dummy.position.set(r.x, surfaceY + (trueAltitude ? 0 : 0.2 * sc), r.y);
        dummy.scale.setScalar(sc);
        dummy.updateMatrix();
        crystal.setMatrixAt(rareCount, dummy.matrix);
        rareCount++;
      } else {
        const sc = 11.5 * (0.55 + 0.45 * fill);
        dummy.position.set(r.x, surfaceY + (trueAltitude ? 0 : 0.39 * sc), r.y);
        dummy.scale.setScalar(sc);
        dummy.updateMatrix();
        sBase.setMatrixAt(heavyCount, dummy.matrix);
        sCore.setMatrixAt(heavyCount, dummy.matrix);
        heavyCount++;
      }
    }

    canopy.count = treeCount;
    trunk.count = treeCount;
    crystal.count = rareCount;
    sBase.count = heavyCount;
    sCore.count = heavyCount;

    canopy.instanceMatrix.needsUpdate = true;
    trunk.instanceMatrix.needsUpdate = true;
    crystal.instanceMatrix.needsUpdate = true;
    sBase.instanceMatrix.needsUpdate = true;
    sCore.instanceMatrix.needsUpdate = true;
  }, [resources, worldSize, seed, showTerrain, trueAltitude, dummy]);

  return (
    <group>
      <instancedMesh ref={canopyRef} args={[treeCanopyGeo, undefined, MAX_RESOURCE_INSTANCES]} castShadow receiveShadow>
        <meshStandardMaterial color="#22c55e" roughness={0.8} />
      </instancedMesh>
      <instancedMesh ref={trunkRef} args={[treeTrunkGeo, undefined, MAX_RESOURCE_INSTANCES]} castShadow>
        <meshStandardMaterial color="#6b3e1b" roughness={0.92} />
      </instancedMesh>
      <instancedMesh ref={crystalRef} args={[crystalGeo, undefined, MAX_RESOURCE_INSTANCES]} castShadow>
        <meshStandardMaterial
          color="#facc15"
          emissive="#ca8a04"
          emissiveIntensity={0.28}
          flatShading
          roughness={0.22}
          metalness={0.28}
        />
      </instancedMesh>
      <instancedMesh ref={shrineBaseRef} args={[shrineBaseGeo, undefined, MAX_RESOURCE_INSTANCES]} castShadow receiveShadow>
        <meshStandardMaterial color="#64748b" flatShading roughness={0.85} />
      </instancedMesh>
      <instancedMesh ref={shrineCoreRef} args={[shrineCrystalGeo, undefined, MAX_RESOURCE_INSTANCES]} castShadow>
        <meshStandardMaterial
          color="#ec4899"
          emissive="#be185d"
          emissiveIntensity={0.35}
          flatShading
          roughness={0.2}
          metalness={0.3}
        />
      </instancedMesh>
    </group>
  );
}

function HeavyProgressRings({
  resources,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  resources: WorldResource[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const [sx, sy] = worldSize;
  const heavy = resources.filter((r) => r.type === 2 && r.progress > 0);
  return (
    <>
      {heavy.map((r) => {
        const yPos =
          (trueAltitude ? r.z : showTerrain ? terrainSurfaceY(r.x, r.y, sx, sy, seed) : r.z) + 0.6;
        return (
          <mesh key={r.id} position={[r.x, yPos, r.y]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[15, 19, 24, 1, 0, (Math.PI * 2 * Math.min(100, r.progress)) / 100]} />
            <meshBasicMaterial color="#f472b6" side={THREE.DoubleSide} />
          </mesh>
        );
      })}
    </>
  );
}

function GroupHulls({
  groups,
  selectedGroupId,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  groups: GroupSummary[];
  selectedGroupId: number | null;
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const [sx, sy] = worldSize;
  return (
    <>
      {groups.map((g) => {
        const cx = g.centroid[0] ?? 0;
        const cy = g.centroid[1] ?? 0;
        const cz = g.centroid[2] ?? 0;
        const radius = g.radius ?? 45;
        const color = new THREE.Color().setHSL(((g.id * 0.6180339) % 1.0), 0.8, 0.55);
        const isSel = g.id === selectedGroupId;
        if (trueAltitude) {
          return (
            <mesh key={g.id} position={[cx, cz, cy]}>
              <sphereGeometry args={[radius, 18, 14]} />
              <meshBasicMaterial
                color={color}
                transparent
                opacity={isSel ? 0.16 : 0.05}
                wireframe={isSel}
                depthWrite={false}
              />
            </mesh>
          );
        }
        const groundY = (showTerrain ? terrainSurfaceY(cx, cy, sx, sy, seed) : 0) + 0.55;
        return (
          <group key={g.id} position={[cx, groundY, cy]}>
            <mesh rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[Math.max(8, radius * 0.72), Math.max(10, radius * 0.78), 28]} />
              <meshBasicMaterial
                color={color}
                transparent
                opacity={isSel ? 0.65 : 0.28}
                side={THREE.DoubleSide}
                depthWrite={false}
              />
            </mesh>
            {isSel && (
              <mesh>
                <sphereGeometry args={[radius * 0.8, 16, 12]} />
                <meshBasicMaterial color={color} transparent opacity={0.14} wireframe depthWrite={false} />
              </mesh>
            )}
          </group>
        );
      })}
    </>
  );
}

function PheromoneCloud({
  pheromones,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  pheromones: WorldPheromone[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const [sx, sy] = worldSize;
    const count = Math.min(pheromones.length, MAX_PHEROMONE_INSTANCES);
    mesh.count = count;
    for (let i = 0; i < count; i++) {
      const p = pheromones[i];
      const py = trueAltitude ? p.z : (showTerrain ? terrainSurfaceY(p.x, p.y, sx, sy, seed) : 0) + 1.5;
      dummy.position.set(p.x, py, p.y);
      const scale = Math.min(24, 6 + p.intensity * 10);
      dummy.scale.setScalar(scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [pheromones, worldSize, seed, showTerrain, trueAltitude, dummy]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, MAX_PHEROMONE_INSTANCES]}>
      <sphereGeometry args={[1, 8, 8]} />
      <meshBasicMaterial color="#2dd4bf" transparent opacity={0.14} depthWrite={false} />
    </instancedMesh>
  );
}

function TerritoryCells({
  territories,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  territories: WorldTerritory[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const [sx, sy] = worldSize;
  return (
    <>
      {territories.map((t, idx) => {
        const color = new THREE.Color().setHSL(((t.group_id * 0.6180339) % 1.0), 0.75, 0.5);
        const yPos = trueAltitude
          ? Math.max(1, t.z)
          : (showTerrain ? terrainSurfaceY(t.x, t.y, sx, sy, seed) : 0) + 0.35;
        return (
          <mesh key={idx} position={[t.x, yPos, t.y]}>
            <boxGeometry args={[92, 1.5, 92]} />
            <meshBasicMaterial color={color} transparent opacity={0.12} depthWrite={false} />
          </mesh>
        );
      })}
    </>
  );
}

function ObstaclesMesh({
  obstacles,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  obstacles: WorldObstacle[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const [sx, sy] = worldSize;
  return (
    <>
      {obstacles.map((o) => {
        const yPos = trueAltitude ? o.z : showTerrain ? terrainSurfaceY(o.x, o.y, sx, sy, seed) : 0;
        return (
          <mesh key={o.id} position={[o.x, yPos, o.y]} castShadow receiveShadow>
            <dodecahedronGeometry args={[o.radius, 0]} />
            <meshStandardMaterial color="#64748b" flatShading roughness={0.88} />
          </mesh>
        );
      })}
    </>
  );
}

function HazardsMesh({
  hazards,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
}: {
  hazards: WorldHazard[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
}) {
  const [sx, sy] = worldSize;
  return (
    <>
      {hazards.map((h) => {
        const yPos = trueAltitude ? h.z : (showTerrain ? terrainSurfaceY(h.x, h.y, sx, sy, seed) : 0) + 8;
        return (
          <mesh key={h.id} position={[h.x, yPos, h.y]}>
            <octahedronGeometry args={[h.radius * 0.45, 0]} />
            <meshStandardMaterial color="#dc2626" emissive="#991b1b" emissiveIntensity={0.6} />
          </mesh>
        );
      })}
    </>
  );
}

function WorldBounds({ size }: { size: [number, number, number] }) {
  const [sx, sy, sz] = size;
  const boxGeo = useMemo(() => new THREE.BoxGeometry(sx, sz, sy), [sx, sy, sz]);
  const edgesGeo = useMemo(() => new THREE.EdgesGeometry(boxGeo), [boxGeo]);

  useEffect(() => {
    return () => {
      boxGeo.dispose();
      edgesGeo.dispose();
    };
  }, [boxGeo, edgesGeo]);

  return (
    <lineSegments position={[sx / 2, sz / 2, sy / 2]} geometry={edgesGeo}>
      <lineBasicMaterial color="#475569" transparent opacity={0.7} />
    </lineSegments>
  );
}

function CameraController({
  defaultTarget,
  cameraPreset,
  presetTrigger,
  agents,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
  selectedAgentId,
  followAgent,
}: {
  defaultTarget: [number, number, number];
  cameraPreset: { pos: [number, number, number]; target: [number, number, number] };
  presetTrigger: number;
  agents: WorldAgent[];
  worldSize: [number, number, number];
  seed: number;
  showTerrain: boolean;
  trueAltitude: boolean;
  selectedAgentId: number | null;
  followAgent: boolean;
}) {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();
  const initializedRef = useRef(false);

  useEffect(() => {
    if (!initializedRef.current && controlsRef.current) {
      controlsRef.current.target.set(...defaultTarget);
      controlsRef.current.update();
      initializedRef.current = true;
    }
  }, [defaultTarget, camera]);

  useEffect(() => {
    if (presetTrigger > 0 && controlsRef.current) {
      camera.position.set(...cameraPreset.pos);
      controlsRef.current.target.set(...cameraPreset.target);
      controlsRef.current.update();
    }
  }, [presetTrigger, cameraPreset, camera]);

  useFrame(() => {
    if (!followAgent || selectedAgentId === null || !controlsRef.current) return;
    const targetAgent = agents.find((a) => a.id === selectedAgentId);
    if (!targetAgent) return;
    const [sx, sy] = worldSize;
    const ty = trueAltitude
      ? targetAgent.z
      : (showTerrain ? Math.max(targetAgent.z, terrainSurfaceY(targetAgent.x, targetAgent.y, sx, sy, seed)) : 0) + 6;
    controlsRef.current.target.lerp(
      new THREE.Vector3(targetAgent.x, ty, targetAgent.y),
      0.15,
    );
    controlsRef.current.update();
  });

  return <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />;
}

export function WorldScene() {
  const seed = useSimulationStore((s) => s.seed);
  const worldSize = useSimulationStore((s) => s.worldSize);
  const agents = useSimulationStore((s) => s.agents);
  const resources = useSimulationStore((s) => s.resources);
  const groups = useSimulationStore((s) => s.groups);
  const obstacles = useSimulationStore((s) => s.obstacles);
  const hazards = useSimulationStore((s) => s.hazards);
  const pheromones = useSimulationStore((s) => s.pheromones);
  const territories = useSimulationStore((s) => s.territories);
  const layers = useSimulationStore((s) => s.layers);
  const colorMode = useSimulationStore((s) => s.colorMode);
  const zSliceHeight = useSimulationStore((s) => s.zSliceHeight);
  const selectedAgentId = useSimulationStore((s) => s.selectedAgentId);
  const selectedGroupId = useSimulationStore((s) => s.selectedGroupId);
  const followAgent = useSimulationStore((s) => s.followAgent);
  const selectAgent = useSimulationStore((s) => s.selectAgent);

  const [sx, sy, sz] = worldSize;
  const { cx, cy, half } = useMemo(() => cityZoneBounds(sx, sy), [sx, sy]);
  const [camPresetId, setCamPresetId] = useState<"skyline" | "street" | "harbor" | "island">("skyline");
  const [presetTrigger, setPresetTrigger] = useState(0);

  const presetMap = useMemo(() => {
    return {
      skyline: {
        pos: [sx * 0.45, Math.min(460, sx * 0.10), sy * 0.72] as [number, number, number],
        target: [sx * 0.36, 75, sy * 0.50] as [number, number, number],
      },
      street: {
        pos: [cx, CITY_GROUND_HEIGHT + 16, cy + half * 0.85] as [number, number, number],
        target: [cx, CITY_GROUND_HEIGHT + 34, cy - half * 0.45] as [number, number, number],
      },
      harbor: {
        pos: [sx * 0.015, 68, sy * 0.41] as [number, number, number],
        target: [sx * 0.075, 28, sy * 0.49] as [number, number, number],
      },
      island: {
        pos: [sx * 0.84, Math.min(980, sx * 0.12), sy * 0.84] as [number, number, number],
        target: [sx * 0.44, 48, sy * 0.48] as [number, number, number],
      },
    };
  }, [sx, sy, cx, cy, half]);

  const activePreset = presetMap[camPresetId];
  const center: [number, number, number] = layers.trueAltitude
    ? [sx / 2, sz / 2, sy / 2]
    : activePreset.target;

  return (
    <div className="relative h-full w-full bg-slate-950">
      <Canvas
        shadows
        gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 0.60 }}
        camera={{
          position: [sx * 0.45, Math.min(480, sx * 0.08), sy * 0.72],
          fov: 45,
          near: 2,
          far: 45000,
        }}
        dpr={[1, 2]}
      >
        <color attach="background" args={["#1d4ed8"]} />
        <fogExp2 attach="fog" args={["#7db8e8", 0.000024]} />
        <AtmosphericSky radius={sx * 3.1} />
        <CloudLayers worldSize={worldSize} />
        <PostProcessingPipeline />
        <ambientLight intensity={0.32} />
        <hemisphereLight args={["#93c5fd", "#6b5434", 0.62]} />
        <directionalLight
          position={[SUN_DIR.x * 2600 + sx * 0.4, SUN_DIR.y * 4600, SUN_DIR.z * 2600 + sy * 0.5]}
          intensity={1.95}
          color="#fff1d6"
          castShadow
          shadow-mapSize={[2048, 2048]}
          shadow-camera-left={-sx * 0.55}
          shadow-camera-right={sx * 0.55}
          shadow-camera-top={sy * 0.55}
          shadow-camera-bottom={-sy * 0.55}
          shadow-camera-near={100}
          shadow-camera-far={16000}
          shadow-bias={-0.0004}
        />

        {layers.terrain && (
          <>
            <MapTerrain size={worldSize} seed={seed} cityEnabled={layers.city} />
            <AmbientIslandScenery worldSize={worldSize} seed={seed} cityEnabled={layers.city} />
          </>
        )}
        <CityAndOceanProps
          worldSize={worldSize}
          seed={seed}
          showCity={layers.city}
          showVehicles={layers.vehicles}
        />
        {layers.bounds && layers.trueAltitude && <WorldBounds size={worldSize} />}
        {layers.grid && (
          <gridHelper
            args={[Math.max(sx, sy), 24, "#7dd3fc", "#1e4b7a"]}
            position={[sx / 2, layers.terrain ? WATER_LEVEL + 0.15 : 0.05, sy / 2]}
          />
        )}
        {layers.zSlice && (
          <mesh position={[sx / 2, zSliceHeight, sy / 2]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[sx, sy]} />
            <meshBasicMaterial color="#38bdf8" transparent opacity={0.12} side={THREE.DoubleSide} />
          </mesh>
        )}

        {layers.territory && (
          <TerritoryCells
            territories={territories}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.pheromone && (
          <PheromoneCloud
            pheromones={pheromones}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.groupHulls && (
          <GroupHulls
            groups={groups}
            selectedGroupId={selectedGroupId}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.obstacles && (
          <ObstaclesMesh
            obstacles={obstacles}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.hazards && (
          <HazardsMesh
            hazards={hazards}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.resources && (
          <ResourcesMesh
            resources={resources}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.heavyRings && (
          <HeavyProgressRings
            resources={resources}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.shadows && (
          <ShadowsMesh
            agents={agents}
            worldSize={worldSize}
            seed={seed}
            showTerrain={layers.terrain}
            trueAltitude={layers.trueAltitude}
          />
        )}
        {layers.agents && (
          <AgentsMesh
            agents={agents}
            colorMode={colorMode}
            worldSize={worldSize}
            seed={seed}
            trueAltitude={layers.trueAltitude}
            showTerrain={layers.terrain}
            selectedAgentId={selectedAgentId}
            onSelectAgent={(id) => selectAgent(id)}
          />
        )}

        <CameraController
          defaultTarget={center}
          cameraPreset={activePreset}
          presetTrigger={presetTrigger}
          agents={agents}
          worldSize={worldSize}
          seed={seed}
          showTerrain={layers.terrain}
          trueAltitude={layers.trueAltitude}
          selectedAgentId={selectedAgentId}
          followAgent={followAgent}
        />
      </Canvas>

      <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-3 rounded-lg bg-slate-900/80 px-3 py-1.5 text-xs text-slate-300 backdrop-blur">
        <span>Color: {colorMode}</span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-green-500" /> Basic
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-yellow-500" /> Rare
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-pink-500" /> Heavy
        </span>
        <span className="text-slate-400">Click any agent to inspect</span>
      </div>

      <div className="absolute bottom-3 right-3 flex items-center gap-1 rounded-lg border border-white/10 bg-slate-900/85 p-1 text-[11px] backdrop-blur-md">
        {(
          [
            ["skyline", "Skyline"],
            ["street", "Street Level"],
            ["harbor", "Harbor Pier"],
            ["island", "Island Overview"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => {
              setCamPresetId(id);
              setPresetTrigger((n) => n + 1);
            }}
            className={`rounded px-2 py-1 font-medium transition ${
              camPresetId === id
                ? "bg-sky-600 text-white shadow-sm"
                : "text-slate-300 hover:bg-slate-800"
            }`}
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}
