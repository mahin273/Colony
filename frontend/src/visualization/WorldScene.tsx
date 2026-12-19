import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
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
import { WATER_LEVEL, terrainSampleAt, terrainSurfaceY } from "./terrain";
import { CityAndOceanProps } from "./CityAndVehicles";
import { createWaterBumpTexture } from "./textures";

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

function SkyDome({ radius }: { radius: number }) {
  const skyGeo = useMemo(() => {
    const geo = new THREE.SphereGeometry(radius, 32, 20);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const top = new THREE.Color("#1e4b85");
    const mid = new THREE.Color("#60a5fa");
    const low = new THREE.Color("#bae6fd");
    const c = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const ny = Math.max(0, pos.getY(i) / radius);
      if (ny < 0.28) {
        c.copy(low).lerp(mid, ny / 0.28);
      } else {
        c.copy(mid).lerp(top, (ny - 0.28) / 0.72);
      }
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return geo;
  }, [radius]);

  useEffect(() => () => skyGeo.dispose(), [skyGeo]);

  return (
    <mesh geometry={skyGeo}>
      <meshBasicMaterial vertexColors side={THREE.BackSide} depthWrite={false} />
    </mesh>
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
  const waterBump = useMemo(() => createWaterBumpTexture(), []);

  const { terrainGeo, waterGeo } = useMemo(() => {
    const seg = 176;
    const geo = new THREE.PlaneGeometry(sx, sy, seg, seg);
    geo.rotateX(-Math.PI / 2);

    const posAttr = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(posAttr.count * 3);

    for (let i = 0; i < posAttr.count; i++) {
      const vx = posAttr.getX(i); // [-sx/2, sx/2]
      const vz = posAttr.getZ(i); // [-sy/2, sy/2]
      const wx = vx + sx * 0.5;
      const wy = vz + sy * 0.5;
      const sample = terrainSampleAt(wx, wy, sx, sy, seed, cityEnabled);

      posAttr.setY(i, sample.height);
      colors[i * 3] = sample.rgb[0] / 255;
      colors[i * 3 + 1] = sample.rgb[1] / 255;
      colors[i * 3 + 2] = sample.rgb[2] / 255;
    }

    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();

    // Endless surrounding ocean extending to horizon (100% of landmass is playable inside [0..sx, 0..sy])
    const wGeo = new THREE.PlaneGeometry(sx * 4.5, sy * 4.5);
    wGeo.rotateX(-Math.PI / 2);

    return { terrainGeo: geo, waterGeo: wGeo };
  }, [sx, sy, seed, cityEnabled]);

  useFrame((_, delta) => {
    waterBump.offset.x = (waterBump.offset.x + delta * 0.03) % 1;
    waterBump.offset.y = (waterBump.offset.y + delta * 0.02) % 1;
  });

  useEffect(() => {
    return () => {
      terrainGeo.dispose();
      waterGeo.dispose();
      waterBump.dispose();
    };
  }, [terrainGeo, waterGeo, waterBump]);

  return (
    <group>
      {/* Full playable continent/archipelago terrain */}
      <mesh geometry={terrainGeo} position={[sx / 2, 0, sy / 2]} receiveShadow>
        <meshStandardMaterial vertexColors roughness={0.86} metalness={0.05} />
      </mesh>
      {/* Reflective shimmering ocean & lakes sheet */}
      <mesh geometry={waterGeo} position={[sx / 2, WATER_LEVEL, sy / 2]} receiveShadow>
        <meshStandardMaterial
          color="#0369a1"
          bumpMap={waterBump}
          bumpScale={0.55}
          transparent
          opacity={0.82}
          roughness={0.12}
          metalness={0.36}
        />
      </mesh>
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
  agents,
  worldSize,
  seed,
  showTerrain,
  trueAltitude,
  selectedAgentId,
  followAgent,
}: {
  defaultTarget: [number, number, number];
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
  const center: [number, number, number] = layers.trueAltitude
    ? [sx / 2, sz / 2, sy / 2]
    : [sx * 0.36, 36, sy * 0.52];

  return (
    <div className="relative h-full w-full bg-slate-950">
      <Canvas
        shadows
        gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.12 }}
        camera={{
          position: [sx * 0.56, Math.min(820, sx * 0.16), sy * 0.78],
          fov: 48,
          near: 2,
          far: 28000,
        }}
        dpr={[1, 2]}
      >
        <color attach="background" args={["#22528a"]} />
        <fog attach="fog" args={["#5b8cc4", sx * 0.75, sx * 2.5]} />
        <SkyDome radius={sx * 3.1} />
        {/* Golden-hour sun disc in sky */}
        <mesh position={[sx * 1.4, sx * 0.55, -sy * 0.6]}>
          <sphereGeometry args={[sx * 0.045, 20, 16]} />
          <meshBasicMaterial color="#fef08a" />
        </mesh>
        <ambientLight intensity={0.48} />
        <hemisphereLight args={["#bae6fd", "#25492e", 0.78]} />
        <directionalLight
          position={[sx * 0.9, 1350, sy * 0.35]}
          intensity={1.65}
          color="#fff7ed"
          castShadow
          shadow-mapSize={[2048, 2048]}
          shadow-camera-left={-sx * 0.55}
          shadow-camera-right={sx * 0.55}
          shadow-camera-top={sy * 0.55}
          shadow-camera-bottom={-sy * 0.55}
          shadow-camera-near={100}
          shadow-camera-far={9000}
          shadow-bias={-0.0005}
        />

        {layers.terrain && (
          <MapTerrain size={worldSize} seed={seed} cityEnabled={layers.city} />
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
    </div>
  );
}
