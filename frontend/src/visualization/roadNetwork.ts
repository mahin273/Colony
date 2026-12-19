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

function maxGroundAcrossRoad(
  x: number,
  z: number,
  rx: number,
  rz: number,
  halfW: number,
  sx: number,
  sy: number,
  seed: number,
  cityEnabled: boolean,
): { centerGround: number; maxGround: number } {
  const c = terrainSurfaceY(x, z, sx, sy, seed, cityEnabled);
  const offsets = [-halfW - 6, -halfW * 0.55, halfW * 0.55, halfW + 6];
  let mx = c;
  for (const off of offsets) {
    const h = terrainSurfaceY(x + rx * off, z + rz * off, sx, sy, seed, cityEnabled);
    if (h > mx) mx = h;
  }
  return { centerGround: c, maxGround: mx };
}

function sampleElevatedCurve(
  anchorsXZ: [number, number][],
  closed: boolean,
  sx: number,
  sy: number,
  seed: number,
  cityEnabled: boolean,
  roadWidth: number,
  clampStartCity = false,
): {
  points: THREE.Vector3[];
  curve: THREE.CatmullRomCurve3;
  piers: { x: number; y: number; z: number; height: number }[];
} {
  const flatVecs = anchorsXZ.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const xzCurve = new THREE.CatmullRomCurve3(flatVecs, closed, "catmullrom", 0.45);
  const xzLen = xzCurve.getLength();
  // Dense ~32m spatial step prevents ridge crests between samples from poking through the asphalt
  const samples = Math.max(48, Math.min(480, Math.ceil(xzLen / 32)));
  const rawPts = xzCurve.getSpacedPoints(samples);
  const halfW = roadWidth * 0.5;

  const rawCenterY: number[] = [];
  const minSafeY: number[] = [];
  const tangentsXZ: [number, number][] = [];

  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    const prev = rawPts[closed ? (i - 1 + rawPts.length) % rawPts.length : Math.max(0, i - 1)];
    const next = rawPts[closed ? (i + 1) % rawPts.length : Math.min(rawPts.length - 1, i + 1)];
    const tx = next.x - prev.x;
    const tz = next.z - prev.z;
    const len = Math.max(1e-6, Math.hypot(tx, tz));
    const rx = -tz / len;
    const rz = tx / len;
    tangentsXZ.push([rx, rz]);

    const { centerGround, maxGround } = maxGroundAcrossRoad(
      p.x,
      p.z,
      rx,
      rz,
      halfW,
      sx,
      sy,
      seed,
      cityEnabled,
    );
    rawCenterY.push(centerGround);

    const bridgeDeckY = WATER_LEVEL + 7.2;
    const groundDeckY = maxGround + 2.8;
    minSafeY.push(centerGround < WATER_LEVEL + 4.0 ? Math.max(bridgeDeckY, groundDeckY) : groundDeckY);
  }

  if (clampStartCity && cityEnabled && minSafeY.length > 0) {
    minSafeY[0] = CITY_GROUND_HEIGHT + 0.55;
  }

  // Upward-only multi-pass smoothing: creates gradual highway viaduct ramps while NEVER dipping below minSafeY
  const smoothY = [...minSafeY];
  for (let pass = 0; pass < 6; pass++) {
    const next = [...smoothY];
    for (let i = 0; i < smoothY.length; i++) {
      if (!closed && (i === 0 || i === smoothY.length - 1)) continue;
      const prev = smoothY[(i - 1 + smoothY.length) % smoothY.length];
      const curr = smoothY[i];
      const nxt = smoothY[(i + 1) % smoothY.length];
      next[i] = Math.max(minSafeY[i], prev * 0.28 + curr * 0.44 + nxt * 0.28);
    }
    for (let i = 0; i < smoothY.length; i++) smoothY[i] = next[i];
  }

  const pts3D = rawPts.map((p, i) => new THREE.Vector3(p.x, smoothY[i], p.z));
  const curve3D = new THREE.CatmullRomCurve3(pts3D, closed, "catmullrom", 0.3);

  const piers: { x: number; y: number; z: number; height: number }[] = [];
  for (let i = 2; i < pts3D.length - 2; i += 4) {
    const clearance = pts3D[i].y - rawCenterY[i];
    if (clearance > 4.2) {
      const colH = Math.max(10, pts3D[i].y - Math.min(rawCenterY[i], WATER_LEVEL - 4.0) + 3);
      const [rx, rz] = tangentsXZ[i];
      const sideX = rx * (roadWidth * 0.34);
      const sideZ = rz * (roadWidth * 0.34);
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
  const baseWidth = Math.max(30, Math.min(58, cell * 0.18));

  const routes: HighwayRoute[] = [];

  // 1. Grand Island Perimeter Beltway Loop (circumnavigating whole map 0.12..0.89)
  const beltwayAnchors: [number, number][] = [
    [sx * 0.12, sy * 0.50],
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
  const belt = sampleElevatedCurve(beltwayAnchors, true, sx, sy, seed, cityEnabled, baseWidth * 1.12);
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
  const ew = sampleElevatedCurve(
    ewAnchors,
    false,
    sx,
    sy,
    seed,
    cityEnabled,
    baseWidth,
    cityEnabled,
  );
  routes.push({
    id: "east-expressway",
    closed: false,
    width: baseWidth,
    points: ew.points,
    curve: ew.curve,
    length: ew.curve.getLength(),
    piers: ew.piers,
  });

  // 3. West Harbor Boulevard (Downtown West -> Beltway -> Santa Monica Pier at sx*0.07)
  const startWestX = cityEnabled ? cx - half : cx - 100;
  const westAnchors: [number, number][] = [
    [startWestX, cy],
    [sx * 0.12, sy * 0.50],
    [sx * 0.075, sy * 0.48],
  ];
  const west = sampleElevatedCurve(
    westAnchors,
    false,
    sx,
    sy,
    seed,
    cityEnabled,
    baseWidth * 0.95,
    cityEnabled,
  );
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
  const north = sampleElevatedCurve(
    northAnchors,
    false,
    sx,
    sy,
    seed,
    cityEnabled,
    baseWidth * 0.95,
    cityEnabled,
  );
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
  const south = sampleElevatedCurve(
    southAnchors,
    false,
    sx,
    sy,
    seed,
    cityEnabled,
    baseWidth * 0.95,
    cityEnabled,
  );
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
  const pass = sampleElevatedCurve(passAnchors, false, sx, sy, seed, cityEnabled, baseWidth * 0.88);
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
  // Emit directly from pre-verified elevated route points so Catmull-Rom chord sag cannot sink below hills
  const pts = route.closed ? [...route.points, route.points[0]] : route.points;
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

    // 4-vertex cross section: deep left embankment apron, left road curb, right road curb, deep right apron
    const vCoord = accumLen / 55;
    positions.push(
      p.x - rx * (halfW + 6.5), p.y - 6.8, p.z - rz * (halfW + 6.5),
      p.x - rx * halfW, p.y, p.z - rz * halfW,
      p.x + rx * halfW, p.y, p.z + rz * halfW,
      p.x + rx * (halfW + 6.5), p.y - 6.8, p.z + rz * (halfW + 6.5),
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
