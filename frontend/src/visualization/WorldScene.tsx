import { useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { useSimulationStore } from "../stores/simulationStore";
import type { WorldAgent, WorldResource } from "../types/simulation";

const MAX_AGENT_INSTANCES = 512;
const MAX_RESOURCE_INSTANCES = 256;

function AgentsMesh({ agents }: { agents: WorldAgent[] }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const color = useMemo(() => new THREE.Color(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    const count = Math.min(agents.length, MAX_AGENT_INSTANCES);
    mesh.count = count;

    for (let i = 0; i < count; i++) {
      const a = agents[i];
      // Map simulation (x, y, z-altitude) -> Three.js (x, z, y) so altitude is vertical Y.
      dummy.position.set(a.x, a.z, a.y);
      const energyRatio = Math.max(0.25, Math.min(1.4, a.energy / 100));
      const scale = 4.5 + energyRatio * 2.0;
      dummy.scale.setScalar(scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      // Action 0 = SEEK_FOOD (sky blue), Action 2 = EXPLORE (indigo/violet), low energy shifts warm.
      if (a.energy < 30) {
        color.set("#f97316");
      } else if (a.action === 0) {
        color.set("#38bdf8");
      } else {
        color.set("#a78bfa");
      }
      mesh.setColorAt(i, color);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [agents, dummy, color]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, MAX_AGENT_INSTANCES]}>
      <sphereGeometry args={[1, 12, 12]} />
      <meshStandardMaterial roughness={0.35} metalness={0.1} />
    </instancedMesh>
  );
}

function ResourcesMesh({ resources }: { resources: WorldResource[] }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const color = useMemo(() => new THREE.Color(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    const count = Math.min(resources.length, MAX_RESOURCE_INSTANCES);
    mesh.count = count;

    for (let i = 0; i < count; i++) {
      const r = resources[i];
      dummy.position.set(r.x, r.z, r.y);
      const fill = r.max_capacity > 0 ? Math.max(0.15, r.quantity / r.max_capacity) : 0.5;
      const baseScale = r.type === 2 ? 12 : r.type === 1 ? 8.5 : 7;
      dummy.scale.setScalar(baseScale * (0.45 + 0.55 * fill));
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      if (r.type === 0) {
        color.set("#22c55e"); // basic
      } else if (r.type === 1) {
        color.set("#eab308"); // rare
      } else {
        color.set("#ec4899"); // heavy
      }
      mesh.setColorAt(i, color);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [resources, dummy, color]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, MAX_RESOURCE_INSTANCES]}>
      <icosahedronGeometry args={[1, 1]} />
      <meshStandardMaterial roughness={0.4} metalness={0.2} />
    </instancedMesh>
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

export function WorldScene() {
  const worldSize = useSimulationStore((s) => s.worldSize);
  const agents = useSimulationStore((s) => s.agents);
  const resources = useSimulationStore((s) => s.resources);
  const layers = useSimulationStore((s) => s.layers);
  const zSliceHeight = useSimulationStore((s) => s.zSliceHeight);

  const [sx, sy, sz] = worldSize;
  const center: [number, number, number] = [sx / 2, sz / 2, sy / 2];

  return (
    <div className="relative h-full w-full bg-slate-950">
      <Canvas
        camera={{ position: [sx * 1.15, sz * 1.8, sy * 1.15], fov: 48, near: 1, far: 6000 }}
        dpr={[1, 2]}
      >
        <color attach="background" args={["#020617"]} />
        <fog attach="fog" args={["#020617", 1100, 3200]} />
        <ambientLight intensity={0.75} />
        <directionalLight position={[600, 900, 500]} intensity={1.1} />

        {layers.bounds && <WorldBounds size={worldSize} />}
        {layers.grid && (
          <gridHelper
            args={[Math.max(sx, sy), 20, "#334155", "#1e293b"]}
            position={[sx / 2, 0.1, sy / 2]}
          />
        )}
        {layers.zSlice && (
          <mesh position={[sx / 2, zSliceHeight, sy / 2]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[sx, sy]} />
            <meshBasicMaterial color="#38bdf8" transparent opacity={0.12} side={THREE.DoubleSide} />
          </mesh>
        )}

        {layers.resources && <ResourcesMesh resources={resources} />}
        {layers.agents && <AgentsMesh agents={agents} />}

        <OrbitControls target={center} makeDefault enableDamping dampingFactor={0.08} />
      </Canvas>

      <div className="pointer-events-none absolute bottom-3 left-3 flex gap-3 rounded-lg bg-slate-900/80 px-3 py-1.5 text-xs text-slate-300 backdrop-blur">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Seeking Food
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-violet-400" /> Exploring
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> Low Energy
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-green-500" /> Basic
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-yellow-500" /> Rare
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-pink-500" /> Heavy
        </span>
      </div>
    </div>
  );
}
