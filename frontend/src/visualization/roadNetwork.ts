import * as THREE from "three";
import { CITY_GROUND_HEIGHT, WATER_LEVEL, cityZoneBounds, terrainSurfaceY } from "./terrain";

export interface HighwayRoute {
  id: string;
  closed: boolean;
  width: number;
  points: THREE.Vector3[];
  curve: THREE.CatmullRomCurve3;
  length: number;
  piers: { x: number; y: number; z: number; height: number }[];
}

function sampleElevatedCurve(
  anchorsXZ: [number, number][],
  closed: boolean,
  samples: number,
  sx: number,
  sy: number,
  seed: number,
  cityEnabled: boolean,
  roadWidth: number,
): { points: THREE.Vector3[]; curve: THREE.CatmullRomCurve3; piers: { x: number; y: number; z: number; height: number }[] } {
  const flatVecs = anchorsXZ.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const xzCurve = new THREE.CatmullRomCurve3(flatVecs, closed, "catmullrom", 0.45);
  const rawPts = xzCurve.getSpacedPoints(samples);

  const rawGroundY: number[] = [];
  const rawRoadY: number[] = [];

  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    const gY = terrainSurfaceY(p.x, p.z, sx, sy, seed, cityEnabled);
    rawGroundY.push(gY);
    // Keep causeways/bridges safely elevated over water bays & lakes
    const bridgeDeckY = WATER_LEVEL + 6.8;
    rawRoadY.push(gY < WATER_LEVEL + 4.2 ? bridgeDeckY : gY + 1.05);
  }

  // Smooth elevation profile so highway ramps flow naturally across hills & valleys
  const smoothY = [...rawRoadY];
  for (let pass = 0; pass < 3; pass++) {
    const next = [...smoothY];
    for (let i = 0; i < smoothY.length; i++) {
      if (!closed && (i === 0 || i === smoothY.length - 1)) continue;
      const prev = smoothY[(i - 1 + smoothY.length) % smoothY.length];
      const curr = smoothY[i];
      const nxt = smoothY[(i + 1) % smoothY.length];
      next[i] = Math.max(curr, prev * 0.25 + curr * 0.5 + nxt * 0.25);
    }
    for (let i = 0; i < smoothY.length; i++) smoothY[i] = next[i];
  }

  // Re-clamp non-closed endpoints to terrain/city deck so junctions match flush
  if (!closed && smoothY.length > 0) {
    smoothY[0] = rawRoadY[0];
    smoothY[smoothY.length - 1] = rawRoadY[rawRoadY.length - 1];
  }

  const pts3D = rawPts.map((p, i) => new THREE.Vector3(p.x, smoothY[i], p.z));
  const curve3D = new THREE.CatmullRomCurve3(pts3D, closed, "catmullrom", 0.35);

  const piers: { x: number; y: number; z: number; height: number }[] = [];
  for (let i = 2; i < pts3D.length - 2; i += 4) {
    const clearance = pts3D[i].y - rawGroundY[i];
    if (clearance > 3.6) {
      const colH = Math.max(8, pts3D[i].y - Math.min(rawGroundY[i], WATER_LEVEL - 4.0) + 2);
      const t = i / (pts3D.length - 1);
      const tang = curve3D.getTangentAt(Math.min(1, Math.max(0, t)));
      const sideX = -tang.z * (roadWidth * 0.34);
      const sideZ = tang.x * (roadWidth * 0.34);
      piers.push({
        x: pts3D[i].x + sideX,
        y: pts3D[i].y - colH * 0.5 - 0.5,
        z: pts3D[i].z + sideZ,
        height: colH,
      });
      piers.push({
        x: pts3D[i].x - sideX,
        y: pts3D[i].y - colH * 0.5 - 0.5,
        z: pts3D[i].z - sideZ,
        height: colH,
      });
    }
  }

  return { points: pts3D, curve: curve3D, piers };
}

export function buildIslandRoadRoutes(
  worldSize: [number, number, number],
  seed: number,
  cityEnabled: boolean,
  bridgeLen = 460,
): HighwayRoute[] {
  const [sx, sy] = worldSize;
  const { cx, cy, half } = cityZoneBounds(sx, sy);
  const cell = (half * 2) / 4;
  const baseWidth = Math.max(28, Math.min(54, cell * 0.17));

  const routes: HighwayRoute[] = [];

  // 1. Grand Island Perimeter Beltway Loop (circumnavigating whole map 0.11..0.89)
  const beltwayAnchors: [number, number][] = [
    [sx * 0.12, sy * 0.52],
    [sx * 0.14, sy * 0.18],
    [sx * 0.36, sy * 0.11],
    [sx * 0.64, sy * 0.12],
    [sx * 0.87, sy * 0.18],
    [sx * 0.90, sy * 0.50],
    [sx * 0.87, sy * 0.83],
    [sx * 0.62, sy * 0.89],
    [sx * 0.36, sy * 0.88],
    [sx * 0.14, sy * 0.82],
  ];
  const belt = sampleElevatedCurve(beltwayAnchors, true, 160, sx, sy, seed, cityEnabled, baseWidth * 1.12);
  routes.push({
    id: "island-beltway",
    closed: true,
    width: baseWidth * 1.12,
    points: belt.points,
    curve: belt.curve,
    length: belt.curve.getLength(),
    piers: belt.piers,
  });

  // 2. East-West Cross-Island Expressway (Suspension Bridge -> East Beltway)
  const startEastX = cityEnabled ? cx + half + bridgeLen - 8 : cx + 100;
  const ewAnchors: [number, number][] = [
    [startEastX, cy],
    [sx * 0.64, cy - sy * 0.04],
    [sx * 0.78, cy - sy * 0.03],
    [sx * 0.90, sy * 0.50],
  ];
  const ew = sampleElevatedCurve(ewAnchors, false, 64, sx, sy, seed, cityEnabled, baseWidth);
  if (cityEnabled && ew.points.length > 0) {
    ew.points[0].y = CITY_GROUND_HEIGHT + 0.5;
  }
  routes.push({
    id: "east-expressway",
    closed: false,
    width: baseWidth,
    points: ew.points,
    curve: ew.curve,
    length: ew.curve.getLength(),
    piers: ew.piers,
  });

  // 3. West Harbor Connector (Downtown West -> West Coastal Beltway)
  const startWestX = cityEnabled ? cx - half : cx - 100;
  const westAnchors: [number, number][] = [
    [startWestX, cy],
    [(startWestX + sx * 0.12) * 0.5, cy],
    [sx * 0.12, sy * 0.52],
  ];
  const west = sampleElevatedCurve(westAnchors, false, 32, sx, sy, seed, cityEnabled, baseWidth * 0.95);
  routes.push({
    id: "west-harbor-link",
    closed: false,
    width: baseWidth * 0.95,
    points: west.points,
    curve: west.curve,
    length: west.curve.getLength(),
    piers: west.piers,
  });

  // 4. Northbound Mountain Parkway (Downtown North -> North Coastal Beltway)
  const startNorthY = cityEnabled ? cy - half : cy - 100;
  const northAnchors: [number, number][] = [
    [cx, startNorthY],
    [cx + sx * 0.02, sy * 0.25],
    [sx * 0.36, sy * 0.11],
  ];
  const north = sampleElevatedCurve(northAnchors, false, 44, sx, sy, seed, cityEnabled, baseWidth * 0.95);
  routes.push({
    id: "north-parkway",
    closed: false,
    width: baseWidth * 0.95,
    points: north.points,
    curve: north.curve,
    length: north.curve.getLength(),
    piers: north.piers,
  });

  // 5. South Coast Parkway (Downtown South -> South Coastal Beltway)
  const startSouthY = cityEnabled ? cy + half : cy + 100;
  const southAnchors: [number, number][] = [
    [cx, startSouthY],
    [cx + sx * 0.02, sy * 0.78],
    [sx * 0.36, sy * 0.88],
  ];
  const south = sampleElevatedCurve(southAnchors, false, 44, sx, sy, seed, cityEnabled, baseWidth * 0.95);
  routes.push({
    id: "south-parkway",
    closed: false,
    width: baseWidth * 0.95,
    points: south.points,
    curve: south.curve,
    length: south.curve.getLength(),
    piers: south.piers,
  });

  // 6. Northeast Mountain Pass Shortcut (North Spine -> East Expressway)
  const passAnchors: [number, number][] = [
    [sx * 0.64, sy * 0.12],
    [sx * 0.66, sy * 0.30],
    [sx * 0.64, cy - sy * 0.04],
  ];
  const pass = sampleElevatedCurve(passAnchors, false, 42, sx, sy, seed, cityEnabled, baseWidth * 0.88);
  routes.push({
    id: "ne-mountain-pass",
    closed: false,
    width: baseWidth * 0.88,
    points: pass.points,
    curve: pass.curve,
    length: pass.curve.getLength(),
    piers: pass.piers,
  });

  return routes;
}

export function buildRoadRibbonGeometry(route: HighwayRoute): THREE.BufferGeometry {
  const segs = Math.max(24, route.points.length * 2);
  const pts = route.curve.getSpacedPoints(segs);
  const halfW = route.width * 0.5;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  let accumLen = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (i > 0) accumLen += p.distanceTo(pts[i - 1]);
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(pts.length - 1, i + 1)];
    const tx = next.x - prev.x;
    const tz = next.z - prev.z;
    const len = Math.max(1e-6, Math.hypot(tx, tz));
    const rx = -tz / len;
    const rz = tx / len;

    // 4 vertices across section: left shoulder drop, left edge, right edge, right shoulder drop
    const vCoord = accumLen / 55;
    positions.push(
      p.x - rx * (halfW + 3.5), p.y - 2.4, p.z - rz * (halfW + 3.5),
      p.x - rx * halfW, p.y, p.z - rz * halfW,
      p.x + rx * halfW, p.y, p.z + rz * halfW,
      p.x + rx * (halfW + 3.5), p.y - 2.4, p.z + rz * (halfW + 3.5),
    );
    uvs.push(
      0.0, vCoord,
      0.05, vCoord,
      0.95, vCoord,
      1.0, vCoord,
    );

    if (i < pts.length - 1) {
      const b0 = i * 4;
      const b1 = (i + 1) * 4;
      for (let q = 0; q < 3; q++) {
        const a = b0 + q;
        const b = b0 + q + 1;
        const c = b1 + q;
        const d = b1 + q + 1;
        indices.push(a, c, b, b, c, d);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}
