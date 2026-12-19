import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { CITY_GROUND_HEIGHT, WATER_LEVEL, cityBuildingBoxes, cityZoneBounds, terrainSurfaceY } from "./terrain";
import { buildIslandRoadRoutes, buildRoadRibbonGeometry } from "./roadNetwork";
import {
  createBuildingFacadeTextures,
  createHillsideSignTexture,
  createNeonBillboardTexture,
  createRoadTexture,
} from "./textures";

const CAR_PALETTE = [
  "#dc2626",
  "#2563eb",
  "#eab308",
  "#059669",
  "#f1f5f9",
  "#1e293b",
  "#ea580c",
  "#7c3aed",
];

function buildVehicleAndPropGeometries(): {
  carBodyGeo: THREE.BufferGeometry;
  carCabinGeo: THREE.BufferGeometry;
  carHeadGeo: THREE.BufferGeometry;
  carTailGeo: THREE.BufferGeometry;
  boatHullGeo: THREE.BufferGeometry;
  lampPoleGeo: THREE.BufferGeometry;
  lampBulbGeo: THREE.BufferGeometry;
  umbrellaGeo: THREE.BufferGeometry;
} {
  // Sculpted beveled fastback sports coupe side profile extruded along X
  const bodyShape = new THREE.Shape();
  bodyShape.moveTo(-1.82, 0.24);
  bodyShape.lineTo(1.85, 0.24);
  bodyShape.lineTo(1.92, 0.44);
  bodyShape.quadraticCurveTo(1.70, 0.72, 0.75, 0.78);
  bodyShape.lineTo(0.25, 0.84);
  bodyShape.lineTo(-1.55, 0.88);
  bodyShape.lineTo(-1.86, 0.76);
  bodyShape.closePath();

  const bodyExtrude = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 1.54,
    bevelEnabled: true,
    bevelThickness: 0.12,
    bevelSize: 0.08,
    bevelSegments: 2,
  }).toNonIndexed();
  bodyExtrude.rotateY(Math.PI / 2);
  bodyExtrude.translate(-0.77, 0, 0);

  // Rear wing spoiler
  const wing = new THREE.BoxGeometry(1.48, 0.08, 0.28).toNonIndexed();
  wing.translate(0, 1.02, -1.72);
  const carBodyGeo = mergeGeometries([bodyExtrude, wing], false)!;
  bodyExtrude.dispose();
  wing.dispose();

  // Swept aerodynamic glass greenhouse + 4 deep wheels
  const cabShape = new THREE.Shape();
  cabShape.moveTo(-1.12, 0.74);
  cabShape.lineTo(0.70, 0.74);
  cabShape.quadraticCurveTo(0.22, 1.18, -0.35, 1.18);
  cabShape.quadraticCurveTo(-0.85, 1.16, -1.12, 0.74);
  const cabExt = new THREE.ExtrudeGeometry(cabShape, {
    depth: 1.24,
    bevelEnabled: true,
    bevelThickness: 0.07,
    bevelSize: 0.05,
    bevelSegments: 2,
  }).toNonIndexed();
  cabExt.rotateY(Math.PI / 2);
  cabExt.translate(-0.62, 0, 0);

  const wheels: THREE.BufferGeometry[] = [];
  for (const [wx, wz] of [
    [-0.80, 1.12],
    [0.80, 1.12],
    [-0.80, -1.10],
    [0.80, -1.10],
  ]) {
    const tire = new THREE.CylinderGeometry(0.32, 0.32, 0.24, 14).toNonIndexed();
    tire.rotateZ(Math.PI / 2);
    tire.translate(wx, 0.32, wz);
    wheels.push(tire);
  }
  const carCabinGeo = mergeGeometries([cabExt, ...wheels], false)!;
  cabExt.dispose();
  for (const w of wheels) w.dispose();

  const hlL = new THREE.BoxGeometry(0.28, 0.12, 0.10).toNonIndexed();
  hlL.translate(-0.48, 0.50, 1.92);
  const hlR = new THREE.BoxGeometry(0.28, 0.12, 0.10).toNonIndexed();
  hlR.translate(0.48, 0.50, 1.92);
  const carHeadGeo = mergeGeometries([hlL, hlR], false)!;
  hlL.dispose();
  hlR.dispose();

  // Full-width sports car ruby rear LED lightbar
  const tailStrip = new THREE.BoxGeometry(1.36, 0.11, 0.08).toNonIndexed();
  tailStrip.translate(0, 0.64, -1.90);
  const carTailGeo = mergeGeometries([tailStrip], false)!;
  tailStrip.dispose();

  // Sculpted luxury cabin yacht hull
  const boatShape = new THREE.Shape();
  boatShape.moveTo(-2.7, 0.0);
  boatShape.lineTo(2.4, 0.0);
  boatShape.quadraticCurveTo(3.9, 0.35, 4.3, 1.15);
  boatShape.lineTo(-2.8, 0.95);
  boatShape.closePath();
  const hullExt = new THREE.ExtrudeGeometry(boatShape, {
    depth: 1.95,
    bevelEnabled: true,
    bevelThickness: 0.14,
    bevelSize: 0.10,
    bevelSegments: 2,
  }).toNonIndexed();
  hullExt.rotateY(Math.PI / 2);
  hullExt.translate(-0.975, 0, 0);

  const deckCab = new THREE.BoxGeometry(1.56, 0.85, 2.55).toNonIndexed();
  deckCab.translate(0, 1.38, -0.5);
  const flyBridge = new THREE.BoxGeometry(1.22, 0.52, 1.45).toNonIndexed();
  flyBridge.translate(0, 2.02, -0.75);
  const boatHullGeo = mergeGeometries([hullExt, deckCab, flyBridge], false)!;
  hullExt.dispose();
  deckCab.dispose();
  flyBridge.dispose();

  const pole = new THREE.CylinderGeometry(0.26, 0.36, 12.0, 6).toNonIndexed();
  pole.translate(0, 6.0, 0);
  const arm = new THREE.BoxGeometry(3.2, 0.26, 0.26).toNonIndexed();
  arm.translate(1.4, 11.8, 0);
  const lampPoleGeo = mergeGeometries([pole, arm], false)!;
  pole.dispose();
  arm.dispose();

  const bulb = new THREE.SphereGeometry(0.6, 8, 6).toNonIndexed();
  bulb.translate(2.7, 11.55, 0);
  const lampBulbGeo = mergeGeometries([bulb], false)!;
  bulb.dispose();

  const uShade = new THREE.ConeGeometry(1.4, 0.65, 8).toNonIndexed();
  uShade.translate(0, 1.35, 0);
  const uPole = new THREE.CylinderGeometry(0.08, 0.08, 1.4, 6).toNonIndexed();
  uPole.translate(0, 0.7, 0);
  const umbrellaGeo = mergeGeometries([uShade, uPole], false)!;
  uShade.dispose();
  uPole.dispose();

  return {
    carBodyGeo,
    carCabinGeo,
    carHeadGeo,
    carTailGeo,
    boatHullGeo,
    lampPoleGeo,
    lampBulbGeo,
    umbrellaGeo,
  };
}

function PatrolHelicopter({
  cx,
  cy,
  radius,
  altitude,
  phaseOffset,
  speed,
}: {
  cx: number;
  cy: number;
  radius: number;
  altitude: number;
  phaseOffset: number;
  speed: number;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const rotorRef = useRef<THREE.Mesh>(null);
  const tailRotorRef = useRef<THREE.Mesh>(null);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime() * speed + phaseOffset;
    if (groupRef.current) {
      const px = cx + Math.cos(t) * radius;
      const pz = cy + Math.sin(t * 0.85) * radius * 0.82;
      const vx = -Math.sin(t) * radius;
      const vz = Math.cos(t * 0.85) * radius * 0.82 * 0.85;
      groupRef.current.position.set(px, altitude + Math.sin(t * 2.2) * 8, pz);
      groupRef.current.rotation.set(0.08, Math.atan2(vx, vz), 0);
    }
    if (rotorRef.current) rotorRef.current.rotation.y = clock.getElapsedTime() * 18;
    if (tailRotorRef.current) tailRotorRef.current.rotation.x = clock.getElapsedTime() * 24;
  });

  return (
    <group ref={groupRef} scale={2.5}>
      <mesh castShadow>
        <boxGeometry args={[2.2, 2.0, 5.2]} />
        <meshPhysicalMaterial color="#0f172a" roughness={0.2} metalness={0.8} clearcoat={0.85} />
      </mesh>
      <mesh position={[0, -0.1, 2.6]}>
        <sphereGeometry args={[1.15, 10, 8]} />
        <meshPhysicalMaterial color="#0284c7" roughness={0.08} metalness={0.5} clearcoat={1.0} />
      </mesh>
      <mesh position={[0, 0.3, -4.8]}>
        <boxGeometry args={[0.55, 0.65, 5.6]} />
        <meshStandardMaterial color="#334155" roughness={0.35} metalness={0.7} />
      </mesh>
      <mesh ref={rotorRef} position={[0, 1.35, 0]}>
        <boxGeometry args={[14.5, 0.12, 0.45]} />
        <meshStandardMaterial color="#0f172a" roughness={0.4} metalness={0.8} />
      </mesh>
      <mesh ref={tailRotorRef} position={[0.45, 0.5, -7.4]}>
        <boxGeometry args={[0.1, 2.6, 0.25]} />
        <meshStandardMaterial color="#cbd5e1" />
      </mesh>
      <mesh position={[0, -1.05, 2.4]}>
        <sphereGeometry args={[0.38, 8, 6]} />
        <meshBasicMaterial color={[2.5, 2.2, 1.4]} toneMapped={false} />
      </mesh>
      <mesh position={[0, 0.9, -7.3]}>
        <sphereGeometry args={[0.25, 8, 6]} />
        <meshBasicMaterial color={[2.8, 0.35, 0.35]} toneMapped={false} />
      </mesh>
    </group>
  );
}

function SuspensionBridge({
  startX,
  yDeck,
  zCenter,
  spanLen,
  roadWidth,
  roadTex,
}: {
  startX: number;
  yDeck: number;
  zCenter: number;
  spanLen: number;
  roadWidth: number;
  roadTex: THREE.CanvasTexture;
}) {
  const cableGeos = useMemo(() => {
    const hw = roadWidth * 0.46;
    const midX = startX + spanLen * 0.5;
    const p1X = startX + spanLen * 0.28;
    const p2X = startX + spanLen * 0.72;
    const towerTopY = yDeck + 95;
    const geos: THREE.BufferGeometry[] = [];
    for (const zSign of [-1, 1]) {
      const z = zCenter + zSign * hw;
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(startX, yDeck + 4, z),
        new THREE.Vector3(p1X, towerTopY, z),
        new THREE.Vector3(midX, yDeck + 22, z),
        new THREE.Vector3(p2X, towerTopY, z),
        new THREE.Vector3(startX + spanLen, yDeck + 4, z),
      ]);
      geos.push(new THREE.TubeGeometry(curve, 32, 1.6, 6, false).toNonIndexed());
    }
    const merged = mergeGeometries(geos, false)!;
    for (const g of geos) g.dispose();
    return merged;
  }, [startX, yDeck, zCenter, spanLen, roadWidth]);

  useEffect(() => () => cableGeos.dispose(), [cableGeos]);

  const pylonXs = [startX + spanLen * 0.28, startX + spanLen * 0.72];

  return (
    <group>
      {/* Bridge paved highway deck */}
      <mesh
        position={[startX + spanLen * 0.5, yDeck, zCenter]}
        rotation={[0, Math.PI / 2, 0]}
        receiveShadow
        castShadow
      >
        <boxGeometry args={[roadWidth * 0.85, 2.5, spanLen]} />
        <meshStandardMaterial map={roadTex} roughness={0.78} />
      </mesh>
      {/* International Orange Golden-Gate style cables & Art-Deco pylons */}
      <mesh geometry={cableGeos} castShadow>
        <meshStandardMaterial color="#ea580c" metalness={0.55} roughness={0.35} />
      </mesh>
      {pylonXs.map((px, idx) => (
        <group key={idx} position={[px, yDeck, zCenter]}>
          {[-roadWidth * 0.46, roadWidth * 0.46].map((pz, pIdx) => (
            <group key={pIdx} position={[0, 0, pz]}>
              <mesh position={[0, 48, 0]} castShadow>
                <boxGeometry args={[5.8, 102, 5.8]} />
                <meshStandardMaterial color="#c2410c" metalness={0.45} roughness={0.4} />
              </mesh>
              <mesh position={[0, 100, 0]}>
                <sphereGeometry args={[2.2, 8, 6]} />
                <meshBasicMaterial color={[2.8, 0.35, 0.3]} toneMapped={false} />
              </mesh>
            </group>
          ))}
          <mesh position={[0, 74, 0]}>
            <boxGeometry args={[4.4, 5.0, roadWidth * 0.94]} />
            <meshStandardMaterial color="#c2410c" metalness={0.45} roughness={0.4} />
          </mesh>
          <mesh position={[0, 42, 0]}>
            <boxGeometry args={[4.0, 4.0, roadWidth * 0.94]} />
            <meshStandardMaterial color="#c2410c" metalness={0.45} roughness={0.4} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function PierFerrisWheel({ position }: { position: [number, number, number] }) {
  const wheelRef = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    if (wheelRef.current) wheelRef.current.rotation.z = clock.getElapsedTime() * 0.22;
  });

  return (
    <group position={position}>
      {/* A-frame pier support struts */}
      {[-8, 8].map((zOff, i) => (
        <group key={i} position={[0, 0, zOff]}>
          <mesh position={[-10, 18, 0]} rotation={[0, 0, -0.45]} castShadow>
            <boxGeometry args={[2.4, 42, 2.4]} />
            <meshStandardMaterial color="#e2e8f0" roughness={0.45} metalness={0.3} />
          </mesh>
          <mesh position={[10, 18, 0]} rotation={[0, 0, 0.45]} castShadow>
            <boxGeometry args={[2.4, 42, 2.4]} />
            <meshStandardMaterial color="#e2e8f0" roughness={0.45} metalness={0.3} />
          </mesh>
        </group>
      ))}
      <group ref={wheelRef} position={[0, 34, 0]}>
        <mesh>
          <torusGeometry args={[26, 1.1, 8, 28]} />
          <meshBasicMaterial color={[0.4, 2.2, 2.6]} toneMapped={false} />
        </mesh>
        <mesh>
          <torusGeometry args={[18, 0.7, 6, 20]} />
          <meshBasicMaterial color={[2.5, 0.8, 1.6]} toneMapped={false} />
        </mesh>
        {Array.from({ length: 8 }, (_, idx) => {
          const ang = (idx / 8) * Math.PI * 2;
          return (
            <group key={idx} rotation={[0, 0, ang]}>
              <mesh>
                <boxGeometry args={[0.8, 52, 0.8]} />
                <meshStandardMaterial color="#f8fafc" />
              </mesh>
              <mesh position={[0, 26, 0]}>
                <boxGeometry args={[4.2, 4.2, 5.2]} />
                <meshStandardMaterial color={idx % 2 === 0 ? "#fbbf24" : "#38bdf8"} roughness={0.4} />
              </mesh>
            </group>
          );
        })}
      </group>
    </group>
  );
}

function HillsideLandmarkSign({
  worldSize,
  seed,
  cityEnabled,
}: {
  worldSize: [number, number, number];
  seed: number;
  cityEnabled: boolean;
}) {
  const [sx, sy] = worldSize;
  const { cx, cy, half } = cityZoneBounds(sx, sy);
  const signTex = useMemo(() => createHillsideSignTexture("COLONYWOOD"), []);
  useEffect(() => () => signTex.dispose(), [signTex]);

  const sxPos = cx + 80;
  const szPos = Math.max(sy * 0.14, cy - half - 460);
  const syPos = terrainSurfaceY(sxPos, szPos, sx, sy, seed, true, cityEnabled);

  return (
    <group position={[sxPos, syPos, szPos]} rotation={[0, 0.15, 0]}>
      {[-110, -55, 0, 55, 110].map((px, i) => (
        <mesh key={i} position={[px, 24, -4]} castShadow>
          <boxGeometry args={[3.2, 52, 3.2]} />
          <meshStandardMaterial color="#475569" metalness={0.6} roughness={0.5} />
        </mesh>
      ))}
      <mesh position={[0, 38, 0]} castShadow>
        <planeGeometry args={[280, 72]} />
        <meshBasicMaterial map={signTex} transparent alphaTest={0.35} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

function CaliforniaWindFarm({
  worldSize,
  seed,
  cityEnabled,
}: {
  worldSize: [number, number, number];
  seed: number;
  cityEnabled: boolean;
}) {
  const [sx, sy] = worldSize;
  const rotorRefs = useRef<(THREE.Group | null)[]>([]);
  const turbines = useMemo(() => {
    const pts: [number, number, number][] = [];
    for (let i = 0; i < 7; i++) {
      const x = sx * (0.68 + (i % 4) * 0.055);
      const z = sy * (0.66 + Math.floor(i / 4) * 0.075);
      const y = terrainSurfaceY(x, z, sx, sy, seed, true, cityEnabled);
      if (y > WATER_LEVEL + 4) pts.push([x, y, z]);
    }
    return pts;
  }, [sx, sy, seed, cityEnabled]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    rotorRefs.current.forEach((r, idx) => {
      if (r) r.rotation.z = t * (1.25 + (idx % 3) * 0.25) + idx;
    });
  });

  return (
    <group>
      {turbines.map(([x, y, z], i) => (
        <group key={i} position={[x, y, z]} rotation={[0, -0.55, 0]}>
          <mesh position={[0, 38, 0]} castShadow>
            <cylinderGeometry args={[1.4, 2.8, 76, 8]} />
            <meshStandardMaterial color="#f8fafc" roughness={0.35} />
          </mesh>
          <mesh position={[0, 76, 2]}>
            <boxGeometry args={[4, 4, 8]} />
            <meshStandardMaterial color="#e2e8f0" roughness={0.4} />
          </mesh>
          <group
            ref={(el) => {
              rotorRefs.current[i] = el;
            }}
            position={[0, 76, 6.2]}
          >
            {[0, 1, 2].map((bIdx) => (
              <group key={bIdx} rotation={[0, 0, (bIdx * Math.PI * 2) / 3]}>
                <mesh position={[0, 19, 0]} castShadow>
                  <boxGeometry args={[2.2, 38, 0.7]} />
                  <meshStandardMaterial color="#f8fafc" roughness={0.3} />
                </mesh>
              </group>
            ))}
          </group>
        </group>
      ))}
    </group>
  );
}

export function CityAndOceanProps({
  worldSize,
  seed,
  showCity,
  showVehicles,
}: {
  worldSize: [number, number, number];
  seed: number;
  showCity: boolean;
  showVehicles: boolean;
}) {
  const [sx, sy] = worldSize;
  const { cx, cy, half } = useMemo(() => cityZoneBounds(sx, sy), [sx, sy]);
  const buildings = useMemo(() => cityBuildingBoxes(sx, sy, seed), [sx, sy, seed]);
  const roadTex = useMemo(() => createRoadTexture(), []);
  const { map: facadeMap, emissiveMap: facadeEmissive, normalMap: facadeNormal } = useMemo(
    () => createBuildingFacadeTextures(),
    [],
  );
  const billboards = useMemo(
    () => [
      createNeonBillboardTexture("SANTA MONICA", "PACIFIC COAST PIER", "#38bdf8"),
      createNeonBillboardTexture("SUNSET BLVD", "GOLDEN STATE PLAZA", "#fbbf24"),
      createNeonBillboardTexture("BAYSIDE", "MALIBU BEACH RESORT", "#f472b6"),
      createNeonBillboardTexture("SIERRA", "CALIFORNIA TECH PARK", "#34d399"),
    ],
    [],
  );
  const {
    carBodyGeo,
    carCabinGeo,
    carHeadGeo,
    carTailGeo,
    boatHullGeo,
    lampPoleGeo,
    lampBulbGeo,
    umbrellaGeo,
  } = useMemo(() => buildVehicleAndPropGeometries(), []);

  const towerTex = useMemo(() => {
    const t = facadeMap.clone();
    t.repeat.set(1, 2);
    t.needsUpdate = true;
    return t;
  }, [facadeMap]);

  const towerEmissive = useMemo(() => {
    const t = facadeEmissive.clone();
    t.repeat.set(1, 2);
    t.needsUpdate = true;
    return t;
  }, [facadeEmissive]);

  const towerNormal = useMemo(() => {
    const t = facadeNormal.clone();
    t.repeat.set(1, 2);
    t.needsUpdate = true;
    return t;
  }, [facadeNormal]);

  useEffect(() => {
    return () => {
      roadTex.dispose();
      facadeMap.dispose();
      facadeEmissive.dispose();
      facadeNormal.dispose();
      towerTex.dispose();
      towerEmissive.dispose();
      towerNormal.dispose();
      for (const b of billboards) b.dispose();
      carBodyGeo.dispose();
      carCabinGeo.dispose();
      carHeadGeo.dispose();
      carTailGeo.dispose();
      boatHullGeo.dispose();
      lampPoleGeo.dispose();
      lampBulbGeo.dispose();
      umbrellaGeo.dispose();
    };
  }, [
    roadTex,
    facadeMap,
    facadeEmissive,
    facadeNormal,
    towerTex,
    towerEmissive,
    towerNormal,
    billboards,
    carBodyGeo,
    carCabinGeo,
    carHeadGeo,
    carTailGeo,
    boatHullGeo,
    lampPoleGeo,
    lampBulbGeo,
    umbrellaGeo,
  ]);

  const blocks = 4;
  const cell = (half * 2) / blocks;
  const roadWidth = cell * 0.22;

  const avenues = useMemo(() => {
    const segs: { x: number; z: number; len: number; horiz: boolean }[] = [];
    for (let i = 0; i <= blocks; i++) {
      const offset = -half + i * cell;
      segs.push({ x: cx + offset, z: cy, len: half * 2 + roadWidth, horiz: false });
      segs.push({ x: cx, z: cy + offset, len: half * 2 + roadWidth, horiz: true });
    }
    return segs;
  }, [cx, cy, half, cell, roadWidth]);

  // Full-island curved highway network + concrete viaduct bridge piers
  const bridgeLen = 460;
  const { islandRoutes, islandRoadsGeo, allPiers } = useMemo(() => {
    const routes = buildIslandRoadRoutes(worldSize, seed, showCity, bridgeLen);
    const ribbons = routes.map((r) => buildRoadRibbonGeometry(r));
    const merged = mergeGeometries(ribbons, false)!;
    for (const r of ribbons) r.dispose();
    const piers = routes.flatMap((r) => r.piers);
    return { islandRoutes: routes, islandRoadsGeo: merged, allPiers: piers };
  }, [worldSize, seed, showCity]);

  const highwayPierRef = useRef<THREE.InstancedMesh>(null);
  const highwayPierGeo = useMemo(() => new THREE.CylinderGeometry(2.8, 3.6, 1.0, 8), []);

  useEffect(() => {
    return () => {
      islandRoadsGeo.dispose();
      highwayPierGeo.dispose();
    };
  }, [islandRoadsGeo, highwayPierGeo]);

  useEffect(() => {
    const mesh = highwayPierRef.current;
    if (!mesh) return;
    const dummy = new THREE.Object3D();
    const count = Math.min(allPiers.length, 1400);
    mesh.count = count;
    for (let i = 0; i < count; i++) {
      const p = allPiers[i];
      dummy.position.set(p.x, p.y, p.z);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, p.height, 1);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [allPiers]);

  const lampPoleRef = useRef<THREE.InstancedMesh>(null);
  const lampBulbRef = useRef<THREE.InstancedMesh>(null);
  const lampCount = useMemo(() => {
    const pts: [number, number, number][] = [];
    for (let gx = 0; gx <= blocks; gx++) {
      for (let gy = 0; gy < blocks; gy++) {
        const px = cx - half + gx * cell;
        const pz = cy - half + (gy + 0.5) * cell;
        pts.push([px - roadWidth * 0.56, pz, 0]);
        pts.push([px + roadWidth * 0.56, pz, Math.PI]);
      }
    }
    return pts;
  }, [cx, cy, half, cell, roadWidth]);

  useEffect(() => {
    if (!showCity || !lampPoleRef.current || !lampBulbRef.current) return;
    const dummy = new THREE.Object3D();
    lampPoleRef.current.count = lampCount.length;
    lampBulbRef.current.count = lampCount.length;
    lampCount.forEach(([x, z, yaw], i) => {
      dummy.position.set(x, CITY_GROUND_HEIGHT + 0.1, z);
      dummy.rotation.set(0, yaw, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      lampPoleRef.current!.setMatrixAt(i, dummy.matrix);
      lampBulbRef.current!.setMatrixAt(i, dummy.matrix);
    });
    lampPoleRef.current.instanceMatrix.needsUpdate = true;
    lampBulbRef.current.instanceMatrix.needsUpdate = true;
  }, [lampCount, showCity]);

  const carBodyRef = useRef<THREE.InstancedMesh>(null);
  const carCabRef = useRef<THREE.InstancedMesh>(null);
  const carHeadRef = useRef<THREE.InstancedMesh>(null);
  const carTailRef = useRef<THREE.InstancedMesh>(null);
  const boatRef = useRef<THREE.InstancedMesh>(null);
  const carDummy = useMemo(() => new THREE.Object3D(), []);
  const carColor = useMemo(() => new THREE.Color(), []);
  const tmpPt = useMemo(() => new THREE.Vector3(), []);
  const tmpTang = useMemo(() => new THREE.Vector3(), []);

  const CAR_COUNT = 128;
  const CITY_CAR_COUNT = 44;
  const BOAT_COUNT = 16;

  useEffect(() => {
    const mesh = carBodyRef.current;
    if (!mesh) return;
    for (let i = 0; i < CAR_COUNT; i++) {
      carColor.set(CAR_PALETTE[i % CAR_PALETTE.length]);
      mesh.setColorAt(i, carColor);
    }
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [carColor, showVehicles, showCity]);

  useFrame(({ clock }) => {
    if (!showVehicles) return;
    const t = clock.getElapsedTime();

    if (carBodyRef.current && carCabRef.current && carHeadRef.current && carTailRef.current) {
      const minX = cx - half;
      const maxX = cx + half;
      const minY = cy - half;
      const span = half * 2;
      const laneOffset = roadWidth * 0.22;

      let activeCars = 0;
      for (let i = 0; i < CAR_COUNT; i++) {
        if (i < CITY_CAR_COUNT) {
          if (!showCity) continue;
          const roadIdx = i % (blocks + 1);
          const horiz = i % 2 === 0;
          const dir = i % 4 < 2 ? 1 : -1;
          const speed = 42 + (i % 5) * 12;
          const prog = (((t * speed + i * 167) % span) + span) % span;

          let x: number;
          let z: number;
          let yaw: number;
          if (horiz) {
            z = minY + roadIdx * cell + dir * laneOffset;
            x = dir > 0 ? minX + prog : maxX - prog;
            yaw = dir > 0 ? Math.PI / 2 : -Math.PI / 2;
          } else {
            x = minX + roadIdx * cell - dir * laneOffset;
            z = dir > 0 ? minY + prog : minY + span - prog;
            yaw = dir > 0 ? 0 : Math.PI;
          }
          carDummy.position.set(x, CITY_GROUND_HEIGHT + 0.35, z);
          carDummy.rotation.set(0, yaw, 0);
        } else {
          const hwIdx = i - CITY_CAR_COUNT;
          const route = islandRoutes[hwIdx % islandRoutes.length];
          const dir = hwIdx % 2 === 0 ? 1 : -1;
          const speed = 78 + (hwIdx % 6) * 14;
          const rawU = ((t * speed) / Math.max(1, route.length) + hwIdx * 0.137) % 1;
          const u = dir > 0 ? rawU : 1 - rawU;
          route.curve.getPointAt(u, tmpPt);
          route.curve.getTangentAt(u, tmpTang);
          if (dir < 0) tmpTang.negate();

          const hLen = Math.max(1e-5, Math.hypot(tmpTang.x, tmpTang.z));
          const rightX = -tmpTang.z / hLen;
          const rightZ = tmpTang.x / hLen;
          const hwLane = route.width * 0.22;

          carDummy.position.set(tmpPt.x + rightX * hwLane, tmpPt.y + 0.25, tmpPt.z + rightZ * hwLane);
          const yaw = Math.atan2(tmpTang.x, tmpTang.z);
          const pitch = -Math.asin(Math.max(-0.45, Math.min(0.45, tmpTang.y)));
          carDummy.rotation.set(pitch, yaw, 0, "YXZ");
        }

        carDummy.scale.setScalar(4.4);
        carDummy.updateMatrix();
        carBodyRef.current.setMatrixAt(activeCars, carDummy.matrix);
        carCabRef.current.setMatrixAt(activeCars, carDummy.matrix);
        carHeadRef.current.setMatrixAt(activeCars, carDummy.matrix);
        carTailRef.current.setMatrixAt(activeCars, carDummy.matrix);
        activeCars++;
      }
      carBodyRef.current.count = activeCars;
      carCabRef.current.count = activeCars;
      carHeadRef.current.count = activeCars;
      carTailRef.current.count = activeCars;
      carBodyRef.current.instanceMatrix.needsUpdate = true;
      carCabRef.current.instanceMatrix.needsUpdate = true;
      carHeadRef.current.instanceMatrix.needsUpdate = true;
      carTailRef.current.instanceMatrix.needsUpdate = true;
    }

    if (boatRef.current) {
      const radiusX = sx * 0.56;
      const radiusY = sy * 0.56;
      for (let i = 0; i < BOAT_COUNT; i++) {
        const speed = 0.03 + (i % 3) * 0.012;
        const angle = t * speed * (i % 2 === 0 ? 1 : -1) + (i / BOAT_COUNT) * Math.PI * 2;
        const bx = sx * 0.5 + Math.cos(angle) * radiusX;
        const bz = sy * 0.5 + Math.sin(angle) * radiusY;
        const tangYaw = angle + (i % 2 === 0 ? Math.PI : 0);
        carDummy.position.set(bx, WATER_LEVEL + Math.sin(t * 2.1 + i) * 0.42, bz);
        carDummy.rotation.set(0, -tangYaw, 0);
        carDummy.scale.setScalar(9.0);
        carDummy.updateMatrix();
        boatRef.current.setMatrixAt(i, carDummy.matrix);
      }
      boatRef.current.count = BOAT_COUNT;
      boatRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  const plazaX = cx - half + 1.5 * cell;
  const plazaZ = cy - half + 1.5 * cell;
  const pierX = sx * 0.065;
  const pierZ = sy * 0.48;

  return (
    <group>
      {showCity && (
        <>
          <mesh
            position={[cx, CITY_GROUND_HEIGHT + 0.04, cy]}
            rotation={[-Math.PI / 2, 0, 0]}
            receiveShadow
          >
            <planeGeometry args={[half * 2 + roadWidth * 1.4, half * 2 + roadWidth * 1.4]} />
            <meshStandardMaterial color="#334155" roughness={0.88} metalness={0.05} />
          </mesh>

          {/* Santa Monica Pacific Pier & Rotating Ferris Wheel extending over open western ocean */}
          <group position={[pierX, WATER_LEVEL + 2.6, pierZ]}>
            <mesh receiveShadow castShadow>
              <boxGeometry args={[280, 2.6, 46]} />
              <meshStandardMaterial color="#78563a" roughness={0.86} />
            </mesh>
            {[-120, -40, 40, 120].map((px, idx) => (
              <mesh key={idx} position={[px, -8, 18]}>
                <cylinderGeometry args={[2.0, 2.0, 16, 8]} />
                <meshStandardMaterial color="#334155" roughness={0.9} />
              </mesh>
            ))}
            {[-80, 0, 80].map((px, idx) => (
              <mesh key={`u-${idx}`} geometry={umbrellaGeo} position={[px, 1.3, 12]} scale={8.5} castShadow>
                <meshStandardMaterial color={idx % 2 === 0 ? "#ef4444" : "#38bdf8"} roughness={0.7} />
              </mesh>
            ))}
            <PierFerrisWheel position={[-95, 1.4, -10]} />
            {[-75, 45].map((px, idx) => (
              <mesh
                key={`my-${idx}`}
                geometry={boatHullGeo}
                position={[px, -2.0, idx % 2 === 0 ? 44 : -44]}
                rotation={[0, Math.PI / 2, 0]}
                scale={8.2}
                castShadow
              >
                <meshPhysicalMaterial color="#f8fafc" roughness={0.18} clearcoat={0.8} />
              </mesh>
            ))}
          </group>

          {/* Iconic Hillside COLONYWOOD Sign & Palm Springs Wind Farm */}
          <HillsideLandmarkSign worldSize={worldSize} seed={seed} cityEnabled={showCity} />
          <CaliforniaWindFarm worldSize={worldSize} seed={seed} cityEnabled={showCity} />

          {/* Golden Gate International Orange Suspension Bridge */}
          <SuspensionBridge
            startX={cx + half}
            yDeck={CITY_GROUND_HEIGHT + 0.5}
            zCenter={cy}
            spanLen={bridgeLen}
            roadWidth={roadWidth}
            roadTex={roadTex}
          />
        </>
      )}

      {/* Island-wide paved highway beltway & mountain expressways across the whole map */}
      <mesh geometry={islandRoadsGeo} receiveShadow castShadow>
        <meshStandardMaterial map={roadTex} roughness={0.78} metalness={0.05} />
      </mesh>
      <instancedMesh ref={highwayPierRef} args={[highwayPierGeo, undefined, 1400]} castShadow receiveShadow>
        <meshStandardMaterial color="#475569" roughness={0.85} metalness={0.15} />
      </instancedMesh>

      {showCity && (
        <>

          {/* Paved avenues */}
          {avenues.map((av, idx) => (
            <mesh
              key={idx}
              position={[av.x, CITY_GROUND_HEIGHT + 0.16, av.z]}
              rotation={[-Math.PI / 2, 0, av.horiz ? Math.PI / 2 : 0]}
              receiveShadow
            >
              <planeGeometry args={[roadWidth, av.len]} />
              <meshStandardMaterial map={roadTex} roughness={0.75} metalness={0.08} />
            </mesh>
          ))}

          {/* Avenue streetlights with bloom-enabled warm bulbs */}
          <instancedMesh ref={lampPoleRef} args={[lampPoleGeo, undefined, lampCount.length]} castShadow>
            <meshStandardMaterial color="#475569" roughness={0.4} metalness={0.75} />
          </instancedMesh>
          <instancedMesh ref={lampBulbRef} args={[lampBulbGeo, undefined, lampCount.length]}>
            <meshBasicMaterial color={[2.2, 1.75, 0.85]} toneMapped={false} />
          </instancedMesh>

          {/* Central civic botanical plaza & fountain */}
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 0.35, plazaZ]} receiveShadow>
            <boxGeometry args={[cell * 0.68, 0.5, cell * 0.68]} />
            <meshStandardMaterial color="#166534" roughness={0.92} />
          </mesh>
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 1.4, plazaZ]} receiveShadow>
            <cylinderGeometry args={[28, 30, 1.8, 24]} />
            <meshStandardMaterial color="#cbd5e1" roughness={0.45} />
          </mesh>
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 2.4, plazaZ]}>
            <cylinderGeometry args={[23, 23, 0.6, 24]} />
            <meshPhysicalMaterial color="#0284c7" roughness={0.06} metalness={0.35} clearcoat={0.95} />
          </mesh>

          {/* Architecturally varied skyline towers with billboards */}
          {buildings.map((b, idx) => {
            const archetype = idx % 4;
            const podiumH = Math.max(20, b.tall * 0.22);
            const billboardTex = billboards[idx % billboards.length];

            if (archetype === 0) {
              const midH = b.tall * 1.48;
              const topH = b.tall * 0.65;
              const totalH = podiumH + midH + topH;
              return (
                <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                  <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                    <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                    <meshStandardMaterial color="#334155" roughness={0.52} metalness={0.35} />
                  </mesh>
                  <mesh position={[0, podiumH + midH * 0.5, 0]} castShadow receiveShadow>
                    <cylinderGeometry args={[b.hw * 0.60, b.hw * 0.84, midH, 8]} />
                    <meshStandardMaterial
                      map={towerTex}
                      normalMap={towerNormal}
                      emissiveMap={towerEmissive}
                      emissive="#ffffff"
                      emissiveIntensity={0.7}
                      roughness={0.12}
                      metalness={0.86}
                      envMapIntensity={1.45}
                    />
                  </mesh>
                  <mesh position={[0, podiumH + midH + topH * 0.5, 0]} castShadow>
                    <cylinderGeometry args={[b.hw * 0.30, b.hw * 0.56, topH, 8]} />
                    <meshStandardMaterial
                      map={towerTex}
                      normalMap={towerNormal}
                      emissiveMap={towerEmissive}
                      emissive="#ffffff"
                      emissiveIntensity={0.85}
                      roughness={0.1}
                      metalness={0.9}
                      envMapIntensity={1.6}
                    />
                  </mesh>
                  <mesh position={[0, totalH + 1.2, 0]} rotation={[Math.PI / 2, 0, 0]}>
                    <torusGeometry args={[b.hw * 0.28, 1.4, 8, 16]} />
                    <meshBasicMaterial color={[0.6, 1.8, 2.5]} toneMapped={false} />
                  </mesh>
                  <mesh position={[0, totalH + 22, 0]}>
                    <cylinderGeometry args={[0.8, 2.0, 44, 8]} />
                    <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.2} />
                  </mesh>
                  <mesh position={[0, totalH + 45, 0]}>
                    <sphereGeometry args={[2.4, 8, 6]} />
                    <meshBasicMaterial color={[3.0, 0.3, 0.3]} toneMapped={false} />
                  </mesh>
                </group>
              );
            }

            if (archetype === 1) {
              const towerH = b.tall * 1.50;
              const offset = b.hw * 0.48;
              return (
                <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                  <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                    <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                    <meshStandardMaterial color="#475569" roughness={0.6} metalness={0.25} />
                  </mesh>
                  {[-offset, offset].map((ox, ti) => (
                    <group key={ti} position={[ox, podiumH, 0]}>
                      <mesh position={[0, towerH * 0.5, 0]} castShadow receiveShadow>
                        <boxGeometry args={[b.hw * 0.72, towerH, b.hd * 1.46]} />
                        <meshStandardMaterial
                          map={towerTex}
                          normalMap={towerNormal}
                          emissiveMap={towerEmissive}
                          emissive="#ffffff"
                          emissiveIntensity={0.65}
                          roughness={0.14}
                          metalness={0.82}
                          envMapIntensity={1.45}
                        />
                      </mesh>
                      {[-1, 1].map((sxSign) =>
                        [-1, 1].map((szSign) => (
                          <mesh
                            key={`${sxSign}-${szSign}`}
                            position={[sxSign * b.hw * 0.36, towerH * 0.5, szSign * b.hd * 0.73]}
                          >
                            <boxGeometry args={[3.5, towerH + 4, 3.5]} />
                            <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.3} />
                          </mesh>
                        )),
                      )}
                    </group>
                  ))}
                  <mesh position={[0, podiumH + towerH * 0.66, 0]} castShadow>
                    <boxGeometry args={[b.hw * 0.55, 16, b.hd * 0.68]} />
                    <meshStandardMaterial color="#94a3b8" roughness={0.2} metalness={0.85} />
                  </mesh>
                  {/* Neon billboard perched over the podium plaza */}
                  <mesh position={[0, podiumH + 14, b.hd * 0.96]}>
                    <boxGeometry args={[b.hw * 1.45, 22, 2.5]} />
                    <meshBasicMaterial map={billboardTex} toneMapped={false} />
                  </mesh>
                </group>
              );
            }

            if (archetype === 2) {
              const towerH = b.tall * 1.65;
              const rad = Math.min(b.hw, b.hd) * 0.88;
              return (
                <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                  <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                    <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                    <meshStandardMaterial color="#273647" roughness={0.48} metalness={0.35} />
                  </mesh>
                  <mesh position={[0, podiumH + towerH * 0.5, 0]} castShadow receiveShadow>
                    <cylinderGeometry args={[rad * 0.86, rad, towerH, 28]} />
                    <meshStandardMaterial
                      map={towerTex}
                      normalMap={towerNormal}
                      emissiveMap={towerEmissive}
                      emissive="#ffffff"
                      emissiveIntensity={0.68}
                      roughness={0.1}
                      metalness={0.88}
                      envMapIntensity={1.65}
                    />
                  </mesh>
                  <mesh position={[0, podiumH + towerH + 1.5, 0]}>
                    <cylinderGeometry args={[rad * 0.72, rad * 0.78, 3, 24]} />
                    <meshStandardMaterial color="#1e293b" roughness={0.7} />
                  </mesh>
                  <mesh position={[0, podiumH + towerH + 3.2, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                    <ringGeometry args={[rad * 0.34, rad * 0.44, 24]} />
                    <meshBasicMaterial color={[2.2, 1.8, 0.35]} toneMapped={false} />
                  </mesh>
                </group>
              );
            }

            const t1 = b.tall * 0.85;
            const t2 = b.tall * 0.62;
            return (
              <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                  <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                  <meshStandardMaterial color="#64748b" roughness={0.68} metalness={0.18} />
                </mesh>
                <mesh position={[0, podiumH + t1 * 0.5, 0]} castShadow receiveShadow>
                  <boxGeometry args={[b.hw * 1.55, t1, b.hd * 1.55]} />
                  <meshStandardMaterial
                    map={towerTex}
                    normalMap={towerNormal}
                    emissiveMap={towerEmissive}
                    emissive="#ffffff"
                    emissiveIntensity={0.55}
                    color="#d6d3d1"
                    roughness={0.22}
                    metalness={0.55}
                    envMapIntensity={1.3}
                  />
                </mesh>
                <mesh position={[0, podiumH + t1 + t2 * 0.5, 0]} castShadow receiveShadow>
                  <boxGeometry args={[b.hw * 1.04, t2, b.hd * 1.04]} />
                  <meshStandardMaterial
                    map={towerTex}
                    normalMap={towerNormal}
                    emissiveMap={towerEmissive}
                    emissive="#ffffff"
                    emissiveIntensity={0.65}
                    roughness={0.12}
                    metalness={0.82}
                    envMapIntensity={1.45}
                  />
                </mesh>
                <mesh position={[0, podiumH + t1 + t2 + 2.5, 0]}>
                  <boxGeometry args={[b.hw * 0.92, 3.2, b.hd * 0.92]} />
                  <meshBasicMaterial color={[2.1, 1.5, 0.7]} toneMapped={false} />
                </mesh>
                <mesh position={[0, podiumH + t1 + t2 + 16, 0]}>
                  <boxGeometry args={[b.hw * 1.15, 22, 2.8]} />
                  <meshBasicMaterial map={billboardTex} toneMapped={false} />
                </mesh>
              </group>
            );
          })}
        </>
      )}

      {showVehicles && (
        <group>
          <instancedMesh ref={carBodyRef} args={[carBodyGeo, undefined, CAR_COUNT]} castShadow>
            <meshPhysicalMaterial roughness={0.14} metalness={0.85} clearcoat={1.0} />
          </instancedMesh>
          <instancedMesh ref={carCabRef} args={[carCabinGeo, undefined, CAR_COUNT]} castShadow>
            <meshPhysicalMaterial color="#0f172a" roughness={0.1} metalness={0.5} clearcoat={1.0} />
          </instancedMesh>
          <instancedMesh ref={carHeadRef} args={[carHeadGeo, undefined, CAR_COUNT]}>
            <meshBasicMaterial color={[2.6, 2.4, 1.8]} toneMapped={false} />
          </instancedMesh>
          <instancedMesh ref={carTailRef} args={[carTailGeo, undefined, CAR_COUNT]}>
            <meshBasicMaterial color={[2.8, 0.35, 0.25]} toneMapped={false} />
          </instancedMesh>
          {showCity && (
            <>
              <PatrolHelicopter
                cx={cx}
                cy={cy}
                radius={half * 0.85}
                altitude={CITY_GROUND_HEIGHT + 245}
                phaseOffset={0.4}
                speed={0.22}
              />
              <PatrolHelicopter
                cx={cx - half * 0.25}
                cy={cy + half * 0.2}
                radius={half * 1.1}
                altitude={CITY_GROUND_HEIGHT + 290}
                phaseOffset={3.1}
                speed={-0.16}
              />
            </>
          )}
        </group>
      )}

      {showVehicles && (
        <instancedMesh ref={boatRef} args={[boatHullGeo, undefined, BOAT_COUNT]} castShadow>
          <meshPhysicalMaterial color="#f8fafc" roughness={0.2} metalness={0.18} clearcoat={0.7} />
        </instancedMesh>
      )}
    </group>
  );
}
