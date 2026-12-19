import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { CITY_GROUND_HEIGHT, WATER_LEVEL, cityBuildingBoxes, cityZoneBounds } from "./terrain";
import { createBuildingFacadeTexture, createRoadTexture } from "./textures";

const CAR_PALETTE = [
  "#ef4444",
  "#3b82f6",
  "#eab308",
  "#10b981",
  "#f8fafc",
  "#1e293b",
  "#f97316",
  "#8b5cf6",
];

function buildVehicleGeometries(): {
  carBodyGeo: THREE.BufferGeometry;
  carCabinGeo: THREE.BufferGeometry;
  carLightGeo: THREE.BufferGeometry;
  boatHullGeo: THREE.BufferGeometry;
} {
  // Stylized GTA-like street car silhouette (length along +Z)
  const chassis = new THREE.BoxGeometry(1.4, 0.55, 3.1).toNonIndexed();
  chassis.translate(0, 0.48, 0);
  const wheelOffsets: [number, number][] = [
    [-0.72, 0.95],
    [0.72, 0.95],
    [-0.72, -0.95],
    [0.72, -0.95],
  ];
  const wheels = wheelOffsets.map(([wx, wz]) => {
    const w = new THREE.CylinderGeometry(0.3, 0.3, 0.22, 10).toNonIndexed();
    w.rotateZ(Math.PI / 2);
    w.translate(wx, 0.3, wz);
    return w;
  });
  const carBodyGeo = mergeGeometries([chassis], false)!;
  chassis.dispose();

  const cab = new THREE.BoxGeometry(1.18, 0.46, 1.55).toNonIndexed();
  cab.translate(0, 0.96, -0.15);
  const carCabinGeo = mergeGeometries([cab, ...wheels], false)!;
  cab.dispose();
  for (const w of wheels) w.dispose();

  const hlL = new THREE.BoxGeometry(0.26, 0.14, 0.08).toNonIndexed();
  hlL.translate(-0.44, 0.54, 1.56);
  const hlR = new THREE.BoxGeometry(0.26, 0.14, 0.08).toNonIndexed();
  hlR.translate(0.44, 0.54, 1.56);
  const carLightGeo = mergeGeometries([hlL, hlR], false)!;
  hlL.dispose();
  hlR.dispose();

  const hull = new THREE.BoxGeometry(1.9, 0.7, 4.6).toNonIndexed();
  hull.translate(0, 0.25, 0);
  const bow = new THREE.ConeGeometry(0.95, 1.6, 4).toNonIndexed();
  bow.rotateY(Math.PI / 4);
  bow.rotateX(Math.PI / 2);
  bow.scale(1.0, 0.5, 1.0);
  bow.translate(0, 0.35, 2.95);
  const deckCab = new THREE.BoxGeometry(1.3, 0.75, 1.9).toNonIndexed();
  deckCab.translate(0, 0.95, -0.4);
  const boatHullGeo = mergeGeometries([hull, bow, deckCab], false)!;
  hull.dispose();
  bow.dispose();
  deckCab.dispose();

  return { carBodyGeo, carCabinGeo, carLightGeo, boatHullGeo };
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
  const facadeTex = useMemo(() => createBuildingFacadeTexture(), []);
  const { carBodyGeo, carCabinGeo, carLightGeo, boatHullGeo } = useMemo(
    () => buildVehicleGeometries(),
    [],
  );

  useEffect(() => {
    return () => {
      roadTex.dispose();
      facadeTex.dispose();
      carBodyGeo.dispose();
      carCabinGeo.dispose();
      carLightGeo.dispose();
      boatHullGeo.dispose();
    };
  }, [roadTex, facadeTex, carBodyGeo, carCabinGeo, carLightGeo, boatHullGeo]);

  // Road lines along the 4x4 city grid (5 NS avenues, 5 EW streets)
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

  // Animated vehicles on the road network + boats on the ocean
  const carBodyRef = useRef<THREE.InstancedMesh>(null);
  const carCabRef = useRef<THREE.InstancedMesh>(null);
  const carLightRef = useRef<THREE.InstancedMesh>(null);
  const boatRef = useRef<THREE.InstancedMesh>(null);
  const carDummy = useMemo(() => new THREE.Object3D(), []);
  const carColor = useMemo(() => new THREE.Color(), []);

  const CAR_COUNT = 36;
  const BOAT_COUNT = 10;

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
        const dir = (i % 4 < 2 ? 1 : -1);
        const speed = 34 + (i % 5) * 9;
        const prog = (((t * speed + i * 173) % span) + span) % span;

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
      // Boats patrol outer ocean waters cleanly around coastline perimeter
      const radiusX = sx * 0.56;
      const radiusY = sy * 0.56;
      for (let i = 0; i < BOAT_COUNT; i++) {
        const speed = 0.035 + (i % 3) * 0.012;
        const angle = t * speed * (i % 2 === 0 ? 1 : -1) + (i / BOAT_COUNT) * Math.PI * 2;
        const bx = sx * 0.5 + Math.cos(angle) * radiusX;
        const bz = sy * 0.5 + Math.sin(angle) * radiusY;
        const tangYaw = angle + (i % 2 === 0 ? Math.PI : 0);
        carDummy.position.set(bx, WATER_LEVEL + Math.sin(t * 2 + i) * 0.35, bz);
        carDummy.rotation.set(0, -tangYaw, 0);
        carDummy.scale.setScalar(8.5);
        carDummy.updateMatrix();
        boatRef.current.setMatrixAt(i, carDummy.matrix);
      }
      boatRef.current.count = BOAT_COUNT;
      boatRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  // Civic park plaza center (gx=1, gy=1)
  const plazaX = cx - half + 1.5 * cell;
  const plazaZ = cy - half + 1.5 * cell;

  return (
    <group>
      {showCity && (
        <>
          {/* Grounded city concrete foundation plinth */}
          <mesh position={[cx, CITY_GROUND_HEIGHT - 12.1, cy]} receiveShadow>
            <boxGeometry args={[half * 2 + roadWidth * 1.4, 24, half * 2 + roadWidth * 1.4]} />
            <meshStandardMaterial color="#334155" roughness={0.92} />
          </mesh>

          {/* Paved avenues with lane markings */}
          {avenues.map((av, idx) => (
            <mesh
              key={idx}
              position={[av.x, CITY_GROUND_HEIGHT + 0.15, av.z]}
              rotation={[-Math.PI / 2, 0, av.horiz ? Math.PI / 2 : 0]}
              receiveShadow
            >
              <planeGeometry args={[roadWidth, av.len]} />
              <meshStandardMaterial map={roadTex} roughness={0.78} metalness={0.08} />
            </mesh>
          ))}

          {/* Civic Park Plaza */}
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 0.28, plazaZ]} receiveShadow>
            <boxGeometry args={[cell * 0.65, 0.4, cell * 0.65]} />
            <meshStandardMaterial color="#15803d" roughness={0.9} />
          </mesh>
          <mesh position={[plazaX, CITY_GROUND_HEIGHT + 2.2, plazaZ]} castShadow>
            <cylinderGeometry args={[18, 22, 4, 16]} />
            <meshStandardMaterial color="#0284c7" roughness={0.2} metalness={0.25} />
          </mesh>

          {/* Stepped architectural skyscrapers & city blocks */}
          {buildings.map((b, idx) => {
            const podiumH = Math.max(22, b.tall * 0.24);
            const towerH = b.tall * 1.55;
            const crownH = Math.max(16, b.tall * 0.28);
            const totalH = podiumH + towerH + crownH;
            return (
              <group key={idx} position={[b.bx, CITY_GROUND_HEIGHT, b.by]}>
                {/* Street-level commercial podium (matches backend AABB hw/hd) */}
                <mesh position={[0, podiumH * 0.5, 0]} castShadow receiveShadow>
                  <boxGeometry args={[b.hw * 2, podiumH, b.hd * 2]} />
                  <meshStandardMaterial
                    map={facadeTex}
                    color="#cbd5e1"
                    roughness={0.38}
                    metalness={0.32}
                  />
                </mesh>
                {/* Setback glass skyscraper shaft */}
                <mesh position={[0, podiumH + towerH * 0.5, 0]} castShadow receiveShadow>
                  <boxGeometry args={[b.hw * 1.42, towerH, b.hd * 1.42]} />
                  <meshStandardMaterial
                    map={facadeTex}
                    roughness={b.style === 0 ? 0.18 : 0.36}
                    metalness={b.style === 0 ? 0.62 : 0.35}
                  />
                </mesh>
                {/* Upper penthouse crown */}
                <mesh position={[0, podiumH + towerH + crownH * 0.5, 0]} castShadow>
                  <boxGeometry args={[b.hw * 0.92, crownH, b.hd * 0.92]} />
                  <meshStandardMaterial color="#334155" roughness={0.55} metalness={0.45} />
                </mesh>
                {/* Tall skyscraper beacon spire */}
                {b.tall > 98 && (
                  <mesh position={[0, totalH + 18, 0]}>
                    <cylinderGeometry args={[1.0, 2.6, 36, 8]} />
                    <meshStandardMaterial
                      color="#94a3b8"
                      emissive="#ef4444"
                      emissiveIntensity={0.55}
                      metalness={0.85}
                    />
                  </mesh>
                )}
              </group>
            );
          })}
        </>
      )}

      {/* Animated street vehicles */}
      {showVehicles && showCity && (
        <group>
          <instancedMesh
            ref={carBodyRef}
            args={[carBodyGeo, undefined, CAR_COUNT]}
            castShadow
          >
            <meshStandardMaterial roughness={0.25} metalness={0.65} />
          </instancedMesh>
          <instancedMesh ref={carCabRef} args={[carCabinGeo, undefined, CAR_COUNT]} castShadow>
            <meshStandardMaterial color="#0f172a" roughness={0.2} metalness={0.4} />
          </instancedMesh>
          <instancedMesh ref={carLightRef} args={[carLightGeo, undefined, CAR_COUNT]}>
            <meshBasicMaterial color="#fef08a" />
          </instancedMesh>
        </group>
      )}

      {/* Ocean ships / speedboats */}
      {showVehicles && (
        <instancedMesh ref={boatRef} args={[boatHullGeo, undefined, BOAT_COUNT]} castShadow>
          <meshStandardMaterial color="#f8fafc" roughness={0.3} metalness={0.2} />
        </instancedMesh>
      )}
    </group>
  );
}
