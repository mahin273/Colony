import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { CITY_GROUND_HEIGHT, WATER_LEVEL, cityBuildingBoxes, cityZoneBounds, terrainSurfaceY } from "./terrain";
import { createBuildingFacadeTextures, createRoadTexture } from "./textures";

const CAR_PALETTE = [
  "#ef4444",
  "#3b82f6",
  "#eab308",
  "#10b981",
  "#f8fafc",
  "#334155",
  "#f97316",
  "#6366f1",
];

function buildVehicleAndPropGeometries(): {
  carBodyGeo: THREE.BufferGeometry;
  carCabinGeo: THREE.BufferGeometry;
  carLightGeo: THREE.BufferGeometry;
  boatHullGeo: THREE.BufferGeometry;
  lampPoleGeo: THREE.BufferGeometry;
  lampBulbGeo: THREE.BufferGeometry;
} {
  const chassis = new THREE.BoxGeometry(1.45, 0.52, 3.3).toNonIndexed();
  chassis.translate(0, 0.46, 0);
  const carBodyGeo = mergeGeometries([chassis], false)!;
  chassis.dispose();

  const cab = new THREE.BoxGeometry(1.22, 0.44, 1.65).toNonIndexed();
  cab.translate(0, 0.92, -0.15);
  const wheels: THREE.BufferGeometry[] = [];
  for (const [wx, wz] of [
    [-0.74, 0.98],
    [0.74, 0.98],
    [-0.74, -0.98],
    [0.74, -0.98],
  ]) {
    const w = new THREE.CylinderGeometry(0.28, 0.28, 0.22, 10).toNonIndexed();
    w.rotateZ(Math.PI / 2);
    w.translate(wx, 0.28, wz);
    wheels.push(w);
  }
  const carCabinGeo = mergeGeometries([cab, ...wheels], false)!;
  cab.dispose();
  for (const w of wheels) w.dispose();

  const hlL = new THREE.BoxGeometry(0.24, 0.12, 0.08).toNonIndexed();
  hlL.translate(-0.46, 0.50, 1.66);
  const hlR = new THREE.BoxGeometry(0.24, 0.12, 0.08).toNonIndexed();
  hlR.translate(0.46, 0.50, 1.66);
  const carLightGeo = mergeGeometries([hlL, hlR], false)!;
  hlL.dispose();
  hlR.dispose();

  const hull = new THREE.BoxGeometry(2.0, 0.72, 4.9).toNonIndexed();
  hull.translate(0, 0.24, 0);
  const bow = new THREE.ConeGeometry(1.0, 1.8, 4).toNonIndexed();
  bow.rotateY(Math.PI / 4);
  bow.rotateX(Math.PI / 2);
  bow.scale(1.0, 0.52, 1.0);
  bow.translate(0, 0.34, 3.25);
  const deckCab = new THREE.BoxGeometry(1.42, 0.85, 2.1).toNonIndexed();
  deckCab.translate(0, 1.02, -0.35);
  const boatHullGeo = mergeGeometries([hull, bow, deckCab], false)!;
  hull.dispose();
  bow.dispose();
  deckCab.dispose();

  const pole = new THREE.CylinderGeometry(0.28, 0.38, 12.0, 6).toNonIndexed();
  pole.translate(0, 6.0, 0);
  const arm = new THREE.BoxGeometry(3.2, 0.28, 0.28).toNonIndexed();
  arm.translate(1.4, 11.8, 0);
  const lampPoleGeo = mergeGeometries([pole, arm], false)!;
  pole.dispose();
  arm.dispose();

  const bulb = new THREE.SphereGeometry(0.65, 8, 6).toNonIndexed();
  bulb.translate(2.7, 11.55, 0);
  const lampBulbGeo = mergeGeometries([bulb], false)!;
  bulb.dispose();

  return { carBodyGeo, carCabinGeo, carLightGeo, boatHullGeo, lampPoleGeo, lampBulbGeo };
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
  const { map: facadeMap, emissiveMap: facadeEmissive } = useMemo(
    () => createBuildingFacadeTextures(),
    [],
  );
  const { carBodyGeo, carCabinGeo, carLightGeo, boatHullGeo, lampPoleGeo, lampBulbGeo } = useMemo(
    () => buildVehicleAndPropGeometries(),
    [],
  );

  // Clone scaled textures so curtain-wall repeat aligns properly on towers vs low-rises
  const towerTex = useMemo(() => {
    const t = facadeMap.clone();
    t.repeat.set(1, 3);
    t.needsUpdate = true;
    return t;
  }, [facadeMap]);

  const towerEmissive = useMemo(() => {
    const t = facadeEmissive.clone();
    t.repeat.set(1, 3);
    t.needsUpdate = true;
    return t;
  }, [facadeEmissive]);

  useEffect(() => {
    return () => {
      roadTex.dispose();
      facadeMap.dispose();
      facadeEmissive.dispose();
      towerTex.dispose();
      towerEmissive.dispose();
      carBodyGeo.dispose();
      carCabinGeo.dispose();
      carLightGeo.dispose();
      boatHullGeo.dispose();
      lampPoleGeo.dispose();
      lampBulbGeo.dispose();
    };
  }, [
    roadTex,
    facadeMap,
    facadeEmissive,
    towerTex,
    towerEmissive,
    carBodyGeo,
    carCabinGeo,
    carLightGeo,
    boatHullGeo,
    lampPoleGeo,
    lampBulbGeo,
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

  // Outgoing coastal bridge & eastbound highway segments following terrain
  const highwayPillars = useMemo(() => {
    const segs: { x: number; y: number; z: number; rotY: number; tilt: number; len: number }[] = [];
    // Eastbound highway leaving downtown toward countryside hills
    const steps = 10;
    const stepLen = 95;
    let prevX = cx + half;
    let prevY = CITY_GROUND_HEIGHT + 0.12;
    for (let s = 1; s <= steps; s++) {
      const nx = cx + half + s * stepLen;
      const ny = Math.max(WATER_LEVEL + 4.5, terrainSurfaceY(nx, cy, sx, sy, seed, false) + 1.2);
      const dy = ny - prevY;
      const dist = Math.hypot(stepLen, dy);
      segs.push({
        x: (prevX + nx) * 0.5,
        y: (prevY + ny) * 0.5,
        z: cy,
        rotY: Math.PI / 2,
        tilt: -Math.atan2(dy, stepLen),
        len: dist + 2,
      });
      prevX = nx;
      prevY = ny;
    }
    return segs;
  }, [cx, cy, half, sx, sy, seed]);

  // Populate avenue streetlights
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
  const carLightRef = useRef<THREE.InstancedMesh>(null);
  const boatRef = useRef<THREE.InstancedMesh>(null);
  const carDummy = useMemo(() => new THREE.Object3D(), []);
  const carColor = useMemo(() => new THREE.Color(), []);

  const CAR_COUNT = 42;
  const BOAT_COUNT = 12;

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

    if (showCity && carBodyRef.current && carCabRef.current && carLightRef.current) {
      const minX = cx - half;
      const maxX = cx + half;
      const minY = cy - half;
      const maxY = cy + half;
      const span = half * 2;
      const laneOffset = roadWidth * 0.22;

      for (let i = 0; i < CAR_COUNT; i++) {
        const roadIdx = i % (blocks + 1);
        const horiz = i % 2 === 0;
        const dir = i % 4 < 2 ? 1 : -1;
        const speed = 38 + (i % 5) * 11;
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
          z = dir > 0 ? minY + prog : maxY - prog;
          yaw = dir > 0 ? 0 : Math.PI;
        }

        carDummy.position.set(x, CITY_GROUND_HEIGHT + 0.35, z);
        carDummy.rotation.set(0, yaw, 0);
        carDummy.scale.setScalar(4.4);
        carDummy.updateMatrix();
        carBodyRef.current.setMatrixAt(i, carDummy.matrix);
        carCabRef.current.setMatrixAt(i, carDummy.matrix);
        carLightRef.current.setMatrixAt(i, carDummy.matrix);
      }
      carBodyRef.current.count = CAR_COUNT;
      carCabRef.current.count = CAR_COUNT;
      carLightRef.current.count = CAR_COUNT;
      carBodyRef.current.instanceMatrix.needsUpdate = true;
      carCabRef.current.instanceMatrix.needsUpdate = true;
      carLightRef.current.instanceMatrix.needsUpdate = true;
    }

    if (boatRef.current) {
      const radiusX = sx * 0.56;
      const radiusY = sy * 0.56;
      for (let i = 0; i < BOAT_COUNT; i++) {
        const speed = 0.032 + (i % 3) * 0.012;
        const angle = t * speed * (i % 2 === 0 ? 1 : -1) + (i / BOAT_COUNT) * Math.PI * 2;
        const bx = sx * 0.5 + Math.cos(angle) * radiusX;
        const bz = sy * 0.5 + Math.sin(angle) * radiusY;
        const tangYaw = angle + (i % 2 === 0 ? Math.PI : 0);
        carDummy.position.set(bx, WATER_LEVEL + Math.sin(t * 2.1 + i) * 0.45, bz);
        carDummy.rotation.set(0, -tangYaw, 0);
        carDummy.scale.setScalar(8.8);
        carDummy.updateMatrix();
        boatRef.current.setMatrixAt(i, carDummy.matrix);
      }
      boatRef.current.count = BOAT_COUNT;
      boatRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  const plazaX = cx - half + 1.5 * cell;
  const plazaZ = cy - half + 1.5 * cell;
  const pierX = cx - half - 180;

  return (
    <group>
      {showCity && (
        <>
          {/* Deep architectural granite city foundation */}
          <mesh position={[cx, CITY_GROUND_HEIGHT - 14.1, cy]} receiveShadow>
            <boxGeometry args={[half * 2 + roadWidth * 1.45, 28, half * 2 + roadWidth * 1.45]} />
            <meshStandardMaterial color="#3b4754" roughness={0.88} metalness={0.08} />
          </mesh>

          {/* Coastal harbor pier extending from western seawall toward the ocean */}
          <group position={[pierX, WATER_LEVEL + 2.5, cy]}>
            <mesh receiveShadow castShadow>
              <boxGeometry args={[280, 3.2, 46]} />
              <meshStandardMaterial color="#78563a" roughness={0.85} />
            </mesh>
            {[-120, -40, 40, 120].map((px, idx) => (
              <mesh key={idx} position={[px, -8, 18]}>
                <cylinderGeometry args={[2.2, 2.2, 16, 8]} />
                <meshStandardMaterial color="#334155" roughness={0.9} />
              </mesh>
            ))}
          </group>

          {/* Outgoing countryside highway segments */}
          {highwayPillars.map((seg, i) => (
            <group key={`hw-${i}`} position={[seg.x, seg.y, seg.z]} rotation={[0, seg.rotY, 0]}>
              <mesh rotation={[seg.tilt, 0, 0]} receiveShadow>
                <boxGeometry args={[roadWidth * 0.72, 1.4, seg.len]} />
                <meshStandardMaterial map={roadTex} roughness={0.78} />
              </mesh>
            </group>
          ))}

          {/* Paved avenues */}
          {avenues.map((av, idx) => (
            <mesh
              key={idx}
              position={[av.x, CITY_GROUND_HEIGHT + 0.16, av.z]}
              rotation={[-Math.PI / 2, 0, av.horiz ? Math.PI / 2 : 0]}
              receiveShadow
            >
              <planeGeometry args={[roadWidth, av.len]} />
              <meshStandardMaterial map={roadTex} roughness={0.76} metalness={0.08} />
            </mesh>
          ))}

          {/* Avenue streetlights */}
          <instancedMesh
            ref={lampPoleRef}
            args={[lampPoleGeo, undefined, lampCount.length]}
            castShadow
          >
            <meshStandardMaterial color="#475569" roughness={0.4} metalness={0.7} />
          </instancedMesh>
          <instancedMesh ref={lampBulbRef} args={[lampBulbGeo, undefined, lampCount.length]}>
            <meshStandardMaterial
              color="#fef08a"
              emissive="#fbbf24"
              emissiveIntensity={1.25}
            />
          </instancedMesh>

          {/* Central civic botanical plaza & monument fountain */}
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 0.35, plazaZ]} receiveShadow>
            <boxGeometry args={[cell * 0.68, 0.55, cell * 0.68]} />
            <meshStandardMaterial color="#166534" roughness={0.92} />
          </mesh>
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 1.4, plazaZ]} receiveShadow>
            <cylinderGeometry args={[28, 30, 1.8, 24]} />
            <meshStandardMaterial color="#cbd5e1" roughness={0.45} />
          </mesh>
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 2.4, plazaZ]}>
            <cylinderGeometry args={[23, 23, 0.6, 24]} />
            <meshPhysicalMaterial
              color="#0ea5e9"
              roughness={0.08}
              metalness={0.35}
              clearcoat={0.9}
            />
          </mesh>

          {/* Architecturally varied glass & concrete skyscrapers */}
          {buildings.map((b, idx) => {
            const archetype = idx % 4;
            const podiumH = Math.max(20, b.tall * 0.22);
            const glassRough = 0.14;
            const glassMetal = 0.78;

            if (archetype === 0) {
              // Tapered Crystal Supertall with illuminated spire
              const midH = b.tall * 1.45;
              const topH = b.tall * 0.62;
              const totalH = podiumH + midH + topH;
              return (
                <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                  <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                    <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                    <meshStandardMaterial color="#334155" roughness={0.55} metalness={0.3} />
                  </mesh>
                  <mesh position={[0, podiumH + midH * 0.5, 0]} castShadow receiveShadow>
                    <cylinderGeometry args={[b.hw * 0.62, b.hw * 0.85, midH, 8]} />
                    <meshStandardMaterial
                      map={towerTex}
                      emissiveMap={towerEmissive}
                      emissive="#ffffff"
                      emissiveIntensity={0.45}
                      roughness={glassRough}
                      metalness={glassMetal}
                    />
                  </mesh>
                  <mesh position={[0, podiumH + midH + topH * 0.5, 0]} castShadow>
                    <cylinderGeometry args={[b.hw * 0.34, b.hw * 0.58, topH, 8]} />
                    <meshStandardMaterial
                      map={towerTex}
                      emissiveMap={towerEmissive}
                      emissive="#ffffff"
                      emissiveIntensity={0.55}
                      roughness={0.12}
                      metalness={0.85}
                    />
                  </mesh>
                  <mesh position={[0, totalH + 22, 0]}>
                    <cylinderGeometry args={[0.9, 2.2, 44, 8]} />
                    <meshStandardMaterial
                      color="#cbd5e1"
                      emissive="#ef4444"
                      emissiveIntensity={0.7}
                      metalness={0.9}
                    />
                  </mesh>
                </group>
              );
            }

            if (archetype === 1) {
              // Twin Office Towers joined by an elevated skybridge
              const towerH = b.tall * 1.48;
              const offset = b.hw * 0.48;
              return (
                <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                  <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                    <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                    <meshStandardMaterial color="#475569" roughness={0.62} metalness={0.22} />
                  </mesh>
                  {[-offset, offset].map((ox, ti) => (
                    <mesh key={ti} position={[ox, podiumH + towerH * 0.5, 0]} castShadow receiveShadow>
                      <boxGeometry args={[b.hw * 0.72, towerH, b.hd * 1.48]} />
                      <meshStandardMaterial
                        map={towerTex}
                        emissiveMap={towerEmissive}
                        emissive="#ffffff"
                        emissiveIntensity={0.42}
                        roughness={glassRough}
                        metalness={glassMetal}
                      />
                    </mesh>
                  ))}
                  {/* Skybridge */}
                  <mesh position={[0, podiumH + towerH * 0.66, 0]} castShadow>
                    <boxGeometry args={[b.hw * 0.55, 16, b.hd * 0.68]} />
                    <meshStandardMaterial color="#94a3b8" roughness={0.22} metalness={0.8} />
                  </mesh>
                </group>
              );
            }

            if (archetype === 2) {
              // Cylindrical Curtain-Wall Atrium Tower + rooftop helipad deck
              const towerH = b.tall * 1.62;
              const rad = Math.min(b.hw, b.hd) * 0.88;
              return (
                <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                  <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                    <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                    <meshStandardMaterial color="#273647" roughness={0.5} metalness={0.35} />
                  </mesh>
                  <mesh position={[0, podiumH + towerH * 0.5, 0]} castShadow receiveShadow>
                    <cylinderGeometry args={[rad * 0.86, rad, towerH, 24]} />
                    <meshStandardMaterial
                      map={towerTex}
                      emissiveMap={towerEmissive}
                      emissive="#ffffff"
                      emissiveIntensity={0.48}
                      roughness={0.12}
                      metalness={0.82}
                    />
                  </mesh>
                  <mesh position={[0, podiumH + towerH + 1.5, 0]}>
                    <cylinderGeometry args={[rad * 0.72, rad * 0.78, 3, 24]} />
                    <meshStandardMaterial color="#1e293b" roughness={0.7} />
                  </mesh>
                  <mesh position={[0, podiumH + towerH + 3.2, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                    <ringGeometry args={[rad * 0.34, rad * 0.44, 24]} />
                    <meshBasicMaterial color="#facc15" />
                  </mesh>
                </group>
              );
            }

            // Archetype 3: Stepped Terraced Limestone & Glass HQ
            const t1 = b.tall * 0.85;
            const t2 = b.tall * 0.58;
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
                    emissiveMap={towerEmissive}
                    emissive="#ffffff"
                    emissiveIntensity={0.38}
                    color="#d6d3d1"
                    roughness={0.28}
                    metalness={0.48}
                  />
                </mesh>
                <mesh position={[0, podiumH + t1 + t2 * 0.5, 0]} castShadow receiveShadow>
                  <boxGeometry args={[b.hw * 1.04, t2, b.hd * 1.04]} />
                  <meshStandardMaterial
                    map={towerTex}
                    emissiveMap={towerEmissive}
                    emissive="#ffffff"
                    emissiveIntensity={0.45}
                    roughness={glassRough}
                    metalness={glassMetal}
                  />
                </mesh>
                {/* Rooftop crown terrace */}
                <mesh position={[0, podiumH + t1 + t2 + 4, 0]}>
                  <boxGeometry args={[b.hw * 0.55, 8, b.hd * 0.55]} />
                  <meshStandardMaterial color="#334155" roughness={0.6} />
                </mesh>
              </group>
            );
          })}
        </>
      )}

      {/* Animated street vehicles */}
      {showVehicles && showCity && (
        <group>
          <instancedMesh ref={carBodyRef} args={[carBodyGeo, undefined, CAR_COUNT]} castShadow>
            <meshPhysicalMaterial roughness={0.2} metalness={0.75} clearcoat={0.9} />
          </instancedMesh>
          <instancedMesh ref={carCabRef} args={[carCabinGeo, undefined, CAR_COUNT]} castShadow>
            <meshStandardMaterial color="#0f172a" roughness={0.16} metalness={0.45} />
          </instancedMesh>
          <instancedMesh ref={carLightRef} args={[carLightGeo, undefined, CAR_COUNT]}>
            <meshBasicMaterial color="#fef08a" />
          </instancedMesh>
        </group>
      )}

      {/* Ocean vessels */}
      {showVehicles && (
        <instancedMesh ref={boatRef} args={[boatHullGeo, undefined, BOAT_COUNT]} castShadow>
          <meshPhysicalMaterial color="#f8fafc" roughness={0.22} metalness={0.18} clearcoat={0.6} />
        </instancedMesh>
      )}
    </group>
  );
}
