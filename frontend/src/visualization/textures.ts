import * as THREE from "three";

export function createBuildingFacadeTextures(): {
  map: THREE.CanvasTexture;
  emissiveMap: THREE.CanvasTexture;
} {
  const w = 512;
  const h = 1024;
  const colorCanvas = document.createElement("canvas");
  colorCanvas.width = w;
  colorCanvas.height = h;
  const ctx = colorCanvas.getContext("2d")!;

  const emCanvas = document.createElement("canvas");
  emCanvas.width = w;
  emCanvas.height = h;
  const ectx = emCanvas.getContext("2d")!;

  // Architectural glass base gradient
  const glassGrad = ctx.createLinearGradient(0, 0, 0, h);
  glassGrad.addColorStop(0, "#32587c");
  glassGrad.addColorStop(0.5, "#243f5c");
  glassGrad.addColorStop(1, "#182b42");
  ctx.fillStyle = glassGrad;
  ctx.fillRect(0, 0, w, h);

  ectx.fillStyle = "#000000";
  ectx.fillRect(0, 0, w, h);

  const cols = 16;
  const rows = 40;
  const cw = w / cols;
  const rh = h / rows;

  for (let r = 0; r < rows; r++) {
    // Structural spandrel concrete/steel band every floor
    ctx.fillStyle = r % 5 === 0 ? "#111b2a" : "#182638";
    ctx.fillRect(0, r * rh, w, 5);

    const floorBright = Math.abs(Math.sin(r * 13.7 + 1.9));
    for (let c = 0; c < cols; c++) {
      const n = Math.sin(r * 31.17 + c * 73.91) * 43758.5453;
      const frac = n - Math.floor(n);

      const x0 = c * cw + 2;
      const y0 = r * rh + 5;
      const pw = cw - 3;
      const ph = rh - 6;

      // Crisp tinted architectural glazing
      if (frac > 0.86) {
        ctx.fillStyle = "#93c5fd";
        ectx.fillStyle = floorBright > 0.35 ? "#ffd88a" : "#38bdf8";
        ectx.fillRect(x0 + 1, y0 + 1, pw - 2, ph - 2);
      } else if (frac > 0.72) {
        ctx.fillStyle = "#7dd3fc";
        ectx.fillStyle = "#1e3a5f";
        ectx.fillRect(x0 + 1, y0 + 1, pw - 2, ph - 2);
      } else if (frac > 0.44) {
        ctx.fillStyle = "#2b4b6f";
      } else {
        ctx.fillStyle = "#1b314b";
      }
      ctx.fillRect(x0, y0, pw, ph);

      // Vertical thin aluminum mullion
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(c * cw, r * rh, 2, rh);
    }
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const emissiveMap = new THREE.CanvasTexture(emCanvas);
  emissiveMap.wrapS = THREE.RepeatWrapping;
  emissiveMap.wrapT = THREE.RepeatWrapping;
  emissiveMap.colorSpace = THREE.SRGBColorSpace;
  emissiveMap.anisotropy = 8;

  return { map, emissiveMap };
}

export function createRoadTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 512;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = "#1a2230";
  ctx.fillRect(0, 0, 256, 512);

  // Subtle weathered asphalt grain
  for (let i = 0; i < 3200; i++) {
    const x = (Math.sin(i * 12.9898) * 43758.5453) % 1;
    const y = (Math.sin(i * 78.233) * 23421.631) % 1;
    const px = Math.abs(x) * 256;
    const py = Math.abs(y) * 512;
    ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.035)" : "rgba(0,0,0,0.08)";
    ctx.fillRect(px, py, 2, 2);
  }

  // Clean concrete sidewalks & gutters
  ctx.fillStyle = "#64748b";
  ctx.fillRect(0, 0, 20, 512);
  ctx.fillRect(236, 0, 20, 512);
  ctx.fillStyle = "#334155";
  ctx.fillRect(20, 0, 4, 512);
  ctx.fillRect(232, 0, 4, 512);

  // Double yellow median
  ctx.fillStyle = "#eab308";
  ctx.fillRect(122, 0, 4, 512);
  ctx.fillRect(130, 0, 4, 512);

  // Crisp dashed white lane stripes
  ctx.fillStyle = "#e2e8f0";
  for (let y = 12; y < 512; y += 52) {
    ctx.fillRect(70, y, 4, 24);
    ctx.fillRect(182, y, 4, 24);
  }

  // Pedestrian crosswalk bars near intersection end
  ctx.fillStyle = "rgba(241, 245, 249, 0.72)";
  for (let cx = 28; cx < 228; cx += 18) {
    ctx.fillRect(cx, 6, 10, 22);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

export function createTerrainDetailTexture(): {
  detailMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
} {
  const size = 256;
  const c1 = document.createElement("canvas");
  c1.width = size;
  c1.height = size;
  const ctx = c1.getContext("2d")!;
  const img = ctx.createImageData(size, size);

  const c2 = document.createElement("canvas");
  c2.width = size;
  c2.height = size;
  const bctx = c2.getContext("2d")!;
  const bimg = bctx.createImageData(size, size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;
      const macro =
        Math.sin(u * 2 + Math.cos(v * 3)) * 0.4 +
        Math.cos(v * 4 - Math.sin(u * 5)) * 0.35 +
        Math.sin((u - v) * 9) * 0.25;
      const fine = Math.sin(x * 1.73 + y * 2.41) * Math.cos(x * 0.91 - y * 1.13);
      const val = Math.max(0, Math.min(255, Math.round(224 + macro * 22 + fine * 14)));
      const bval = Math.max(0, Math.min(255, Math.round(128 + macro * 56 + fine * 34)));

      const idx = (y * size + x) * 4;
      img.data[idx] = val;
      img.data[idx + 1] = val;
      img.data[idx + 2] = Math.max(0, val - 6);
      img.data[idx + 3] = 255;

      bimg.data[idx] = bval;
      bimg.data[idx + 1] = bval;
      bimg.data[idx + 2] = bval;
      bimg.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  bctx.putImageData(bimg, 0, 0);

  const detailMap = new THREE.CanvasTexture(c1);
  detailMap.wrapS = THREE.RepeatWrapping;
  detailMap.wrapT = THREE.RepeatWrapping;
  detailMap.repeat.set(38, 38);
  detailMap.colorSpace = THREE.SRGBColorSpace;
  detailMap.anisotropy = 4;

  const bumpMap = new THREE.CanvasTexture(c2);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(38, 38);

  return { detailMap, bumpMap };
}

export function createWaterBumpTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(256, 256);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const u = (x / 256) * Math.PI * 2;
      const v = (y / 256) * Math.PI * 2;
      const w =
        Math.sin(u * 4 + Math.cos(v * 3)) * 0.45 +
        Math.cos(v * 6 - Math.sin(u * 5)) * 0.35 +
        Math.sin((u + v) * 9) * 0.2;
      const val = Math.max(0, Math.min(255, Math.round((w * 0.5 + 0.5) * 255)));
      const idx = (y * 256 + x) * 4;
      img.data[idx] = val;
      img.data[idx + 1] = val;
      img.data[idx + 2] = val;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(44, 44);
  return tex;
}
