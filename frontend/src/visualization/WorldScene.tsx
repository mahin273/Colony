import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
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

function AgentsMesh({
  agents,
  colorMode,
  worldHeight,
  selectedAgentId,
  onSelectAgent,
}: {
  agents: WorldAgent[];
  colorMode: AgentColorMode;
  worldHeight: number;
  selectedAgentId: number | null;
  onSelectAgent: (id: number) => void;
}) {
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
      dummy.position.set(a.x, a.z, a.y);
      const energyRatio = Math.max(0.25, Math.min(1.4, a.energy / 100));
      const isSelected = a.id === selectedAgentId;
      const scale = (4.5 + energyRatio * 2.0) * (isSelected ? 1.55 : 1.0);
      dummy.scale.setScalar(scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      if (isSelected) {
        color.set("#ffffff");
      } else if (colorMode === "lineage") {
        const altLight = 0.42 + 0.25 * Math.min(1, Math.max(0, a.z / Math.max(1, worldHeight)));
        color.setHSL(a.hue, 0.78, altLight);
      } else if (colorMode === "group") {
        if (a.group_id >= 0) {
          color.setHSL(((a.group_id * 0.6180339) % 1.0), 0.8, 0.56);
        } else {
          color.set("#64748b");
        }
      } else {
        color.set(ACTION_COLORS[a.action] ?? "#a78bfa");
      }
      mesh.setColorAt(i, color);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [agents, colorMode, worldHeight, selectedAgentId, dummy, color]);

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.instanceId !== undefined && e.instanceId < agents.length) {
      onSelectAgent(agents[e.instanceId].id);
    }
  };

  return (
    <instancedMesh
      ref={meshRef}
      args={[undefined, undefined, MAX_AGENT_INSTANCES]}
      onClick={handleClick}
    >
      <sphereGeometry args={[1, 12, 12]} />
      <meshStandardMaterial roughness={0.35} metalness={0.1} />
    </instancedMesh>
  );
}

function ShadowsMesh({ agents }: { agents: WorldAgent[] }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const count = Math.min(agents.length, MAX_AGENT_INSTANCES);
    mesh.count = count;
    for (let i = 0; i < count; i++) {
      const a = agents[i];
      dummy.position.set(a.x, 0.35, a.y);
      dummy.rotation.set(-Math.PI / 2, 0, 0);
      dummy.scale.setScalar(4.0);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [agents, dummy]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, MAX_AGENT_INSTANCES]}>
      <circleGeometry args={[1, 10]} />
      <meshBasicMaterial color="#000000" transparent opacity={0.35} />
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

      if (r.type === 0) color.set("#22c55e");
      else if (r.type === 1) color.set("#eab308");
      else color.set("#ec4899");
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

function HeavyProgressRings({ resources }: { resources: WorldResource[] }) {
  const heavy = resources.filter((r) => r.type === 2 && r.progress > 0);
  return (
    <>
      {heavy.map((r) => (
        <mesh key={r.id} position={[r.x, r.z, r.y]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[15, 19, 24, 1, 0, (Math.PI * 2 * Math.min(100, r.progress)) / 100]} />
          <meshBasicMaterial color="#f472b6" side={THREE.DoubleSide} />
        </mesh>
      ))}
    </>
  );
}

function GroupHulls({
  groups,
  selectedGroupId,
}: {
  groups: GroupSummary[];
  selectedGroupId: number | null;
}) {
  return (
    <>
      {groups.map((g) => {
        const cx = g.centroid[0] ?? 0;
        const cy = g.centroid[1] ?? 0;
        const cz = g.centroid[2] ?? 0;
        const radius = g.radius ?? 45;
        const color = new THREE.Color().setHSL(((g.id * 0.6180339) % 1.0), 0.8, 0.55);
        const isSel = g.id === selectedGroupId;
        return (
          <mesh key={g.id} position={[cx, cz, cy]}>
            <sphereGeometry args={[radius, 18, 14]} />
            <meshBasicMaterial
              color={color}
              transparent
              opacity={isSel ? 0.22 : 0.1}
              wireframe={isSel}
              depthWrite={false}
            />
          </mesh>
        );
      })}
    </>
  );
}

function PheromoneCloud({ pheromones }: { pheromones: WorldPheromone[] }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const count = Math.min(pheromones.length, MAX_PHEROMONE_INSTANCES);
    mesh.count = count;
    for (let i = 0; i < count; i++) {
      const p = pheromones[i];
      dummy.position.set(p.x, p.z, p.y);
      const scale = Math.min(24, 6 + p.intensity * 10);
      dummy.scale.setScalar(scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [pheromones, dummy]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, MAX_PHEROMONE_INSTANCES]}>
      <sphereGeometry args={[1, 8, 8]} />
      <meshBasicMaterial color="#2dd4bf" transparent opacity={0.18} depthWrite={false} />
    </instancedMesh>
  );
}

function TerritoryCells({ territories }: { territories: WorldTerritory[] }) {
  return (
    <>
      {territories.map((t, idx) => {
        const color = new THREE.Color().setHSL(((t.group_id * 0.6180339) % 1.0), 0.75, 0.5);
        return (
          <mesh key={idx} position={[t.x, Math.max(1, t.z), t.y]}>
            <boxGeometry args={[92, 4, 92]} />
            <meshBasicMaterial color={color} transparent opacity={0.14} depthWrite={false} />
          </mesh>
        );
      })}
    </>
  );
}

function ObstaclesMesh({ obstacles }: { obstacles: WorldObstacle[] }) {
  return (
    <>
      {obstacles.map((o) => (
        <mesh key={o.id} position={[o.x, o.z, o.y]}>
          <sphereGeometry args={[o.radius, 18, 14]} />
          <meshStandardMaterial color="#f43f5e" transparent opacity={0.35} roughness={0.6} />
        </mesh>
      ))}
    </>
  );
}

function HazardsMesh({ hazards }: { hazards: WorldHazard[] }) {
  return (
    <>
      {hazards.map((h) => (
        <mesh key={h.id} position={[h.x, h.z, h.y]}>
          <octahedronGeometry args={[h.radius * 0.45, 0]} />
          <meshStandardMaterial color="#dc2626" emissive="#991b1b" emissiveIntensity={0.6} />
        </mesh>
      ))}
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
  selectedAgentId,
  followAgent,
}: {
  defaultTarget: [number, number, number];
  agents: WorldAgent[];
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
    controlsRef.current.target.lerp(
      new THREE.Vector3(targetAgent.x, targetAgent.z, targetAgent.y),
      0.15,
    );
    controlsRef.current.update();
  });

  return <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />;
}

export function WorldScene() {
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
  const center: [number, number, number] = [sx / 2, sz / 2, sy / 2];

  return (
    <div className="relative h-full w-full bg-slate-950">
      <Canvas
        camera={{ position: [sx * 1.15, sz * 1.8, sy * 1.15], fov: 48, near: 1, far: 6000 }}
        dpr={[1, 2]}
      >
        <color attach="background" args={["#020617"]} />
        <fog attach="fog" args={["#020617", 1100, 3400]} />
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

        {layers.territory && <TerritoryCells territories={territories} />}
        {layers.pheromone && <PheromoneCloud pheromones={pheromones} />}
        {layers.groupHulls && <GroupHulls groups={groups} selectedGroupId={selectedGroupId} />}
        {layers.obstacles && <ObstaclesMesh obstacles={obstacles} />}
        {layers.hazards && <HazardsMesh hazards={hazards} />}
        {layers.resources && <ResourcesMesh resources={resources} />}
        {layers.heavyRings && <HeavyProgressRings resources={resources} />}
        {layers.shadows && <ShadowsMesh agents={agents} />}
        {layers.agents && (
          <AgentsMesh
            agents={agents}
            colorMode={colorMode}
            worldHeight={sz}
            selectedAgentId={selectedAgentId}
            onSelectAgent={(id) => selectAgent(id)}
          />
        )}

        <CameraController
          defaultTarget={center}
          agents={agents}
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
        <span className="text-slate-400">Click any agent sphere to inspect</span>
      </div>
    </div>
  );
}
