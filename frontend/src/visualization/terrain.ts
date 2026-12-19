export const WATER_LEVEL = 14.0;
export const CITY_GROUND_HEIGHT = 20.5;
const SCALE = 1.0 / 520.0;

function hash2(ix: number, iy: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

function smoothNoise2D(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);

  const a = hash2(ix, iy, seed);
  const b = hash2(ix + 1, iy, seed);
  const c = hash2(ix, iy + 1, seed);
  const d = hash2(ix + 1, iy + 1, seed);

  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm2D(x: number, y: number, seed: number): number {
  let value = 0;
  let amp = 0.52;
  let freq = 1.0;
  let norm = 0;
  for (let oct = 0; oct < 4; oct++) {
    value += amp * (smoothNoise2D(x * freq, y * freq, seed + oct * 1013) * 2 - 1);
    norm += amp;
    amp *= 0.48;
    freq *= 2.05;
  }
  return value / norm;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpRgb(
  c0: readonly [number, number, number],
  c1: readonly [number, number, number],
  t: number,
): [number, number, number] {
  const u = Math.min(1, Math.max(0, t));
  return [lerp(c0[0], c1[0], u), lerp(c0[1], c1[1], u), lerp(c0[2], c1[2], u)];
}

export function cityZoneBounds(sx: number, sy: number): { cx: number; cy: number; half: number } {
  const half = Math.min(680.0, Math.min(sx, sy) * 0.22);
  return { cx: 0.34 * sx, cy: 0.54 * sy, half };
}

export interface CityBuildingBox {
  bx: number;
  by: number;
  hw: number;
  hd: number;
  tall: number;
  style: number; // 0 = glass tower, 1 = stepped skyscraper, 2 = midrise block
}

export function cityBuildingBoxes(sx: number, sy: number, seed: number): CityBuildingBox[] {
  const { cx, cy, half } = cityZoneBounds(sx, sy);
  const blocks = 4;
  const cell = (half * 2.0) / blocks;
  const roadW = cell * 0.24;
  const pad = roadW * 0.5 + 8.0;
  const boxes: CityBuildingBox[] = [];

  for (let gx = 0; gx < blocks; gx++) {
    for (let gy = 0; gy < blocks; gy++) {
      if (gx === 1 && gy === 1) continue; // Civic park plaza
      const bx = cx - half + (gx + 0.5) * cell;
      const by = cy - half + (gy + 0.5) * cell;
      const maxHw = Math.max(14.0, (cell * 0.5 - pad) * 0.85);
      const hHash = ((gx * 73856093) ^ (gy * 19349663) ^ (seed * 83492791)) & 0xffff;
      const hw = maxHw * (0.72 + (hHash % 28) * 0.01);
      const hd = maxHw * (0.72 + ((hHash >> 6) % 28) * 0.01);
      const distCenter = Math.hypot(gx - 1.5, gy - 1.5);
      const tall = distCenter < 1.2 ? 95 + (hHash % 55) : 45 + (hHash % 45);
      const style = hHash % 3;
      boxes.push({ bx, by, hw, hd, tall, style });
    }
  }
  return boxes;
}

export function terrainSampleAt(
  wx: number,
  wy: number,
  sx: number,
  sy: number,
  seed: number,
  cityEnabled = true,
): { elevation: number; height: number; rgb: [number, number, number]; cityBlend: number } {
  const raw = fbm2D(wx * SCALE, wy * SCALE, seed) + 0.16;
  const ridge = fbm2D(wx * SCALE * 2.1 + 19.3, wy * SCALE * 2.1 - 7.1, seed + 7919);

  const nx = (wx / Math.max(1, sx)) * 2.0 - 1.0;
  const ny = (wy / Math.max(1, sy)) * 2.0 - 1.0;
  const radial = Math.max(Math.abs(nx), Math.abs(ny));
  const coastDrop = radial > 0.78 ? Math.min(1.35, Math.max(0, (radial - 0.78) / 0.24)) * 0.95 : 0.0;
  const elevation = Math.max(-1, Math.min(1, raw + 0.14 * ridge - coastDrop));
  const moist = smoothNoise2D(wx / 620 + 31.7, wy / 620 - 11.2, seed + 4099);

  let height: number;
  let rgb: [number, number, number];

  if (elevation < -0.22) {
    const t = (elevation + 1.0) / 0.78;
    height = lerp(2.0, WATER_LEVEL - 0.3, t);
    rgb = lerpRgb([8, 56, 102], [16, 138, 178], t);
  } else if (elevation < -0.06) {
    const t = (elevation + 0.22) / 0.16;
    height = lerp(WATER_LEVEL - 0.3, 16.5, t);
    rgb = lerpRgb([204, 174, 118], [236, 214, 162], t);
  } else if (elevation < 0.26) {
    const t = (elevation + 0.06) / 0.32;
    height = lerp(16.5, 34.5, t);
    const sage = lerpRgb([86, 116, 62], [116, 132, 70], moist);
    const chaparral = lerpRgb([182, 154, 88], [156, 128, 70], t);
    rgb = lerpRgb(chaparral, sage, 0.42 + moist * 0.25);
  } else if (elevation < 0.48) {
    const t = (elevation - 0.26) / 0.22;
    height = lerp(34.5, 60.5, t);
    rgb = lerpRgb([164, 136, 78], [176, 132, 82], t);
  } else if (elevation < 0.68) {
    const t = (elevation - 0.48) / 0.20;
    height = lerp(60.5, 96.5, t);
    rgb = lerpRgb([152, 122, 86], [168, 138, 104], t);
  } else {
    const t = (elevation - 0.68) / 0.32;
    height = lerp(96.5, 132.5, t);
    rgb = lerpRgb([158, 134, 102], [186, 166, 138], t);
  }

  let cityBlend = 0;
  if (cityEnabled) {
    const { cx, cy, half } = cityZoneBounds(sx, sy);
    const apron = half + 105;
    const dx = Math.max(0, Math.abs(wx - cx) - apron);
    const dy = Math.max(0, Math.abs(wy - cy) - apron);
    const dist = Math.hypot(dx, dy);
    const rawB = Math.min(1, Math.max(0, 1 - dist / 200));
    cityBlend = rawB * rawB * (3 - 2 * rawB);
    height = height * (1 - cityBlend) + CITY_GROUND_HEIGHT * cityBlend;
    rgb = lerpRgb(rgb, [58, 66, 76], cityBlend * 0.92);
  }

  return { elevation, height, rgb, cityBlend };
}

export function terrainSurfaceY(
  wx: number,
  wy: number,
  sx: number,
  sy: number,
  seed: number,
  clampWater = true,
  cityEnabled = true,
): number {
  const { height } = terrainSampleAt(wx, wy, sx, sy, seed, cityEnabled);
  return clampWater ? Math.max(WATER_LEVEL, height) : height;
}
