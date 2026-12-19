import * as THREE from "three";

export function createBuildingFacadeTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 512;
  const ctx = canvas.getContext("2d")!;

  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0, "#1e3a5f");
  grad.addColorStop(0.5, "#16263d");
  grad.addColorStop(1, "#0f172a");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 512);

  // Steel mullion grid & varied lit glass office windows
  const cols = 8;
  const rows = 24;
  const cw = 256 / cols;
  const rh = 512 / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const h = Math.sin(r * 19.3 + c * 47.7) * 43758.5453;
      const frac = h - Math.floor(h);
      if (frac > 0.72) ctx.fillStyle = "#fde68a";
      else if (frac > 0.56) ctx.fillStyle = "#7dd3fc";
      else if (frac > 0.42) ctx.fillStyle = "#334e6f";
      else ctx.fillStyle = "#1e2f47";
      ctx.fillRect(c * cw + 4, r * rh + 3, cw - 8, rh - 6);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createRoadTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = "#1f2937";
  ctx.fillRect(0, 0, 128, 256);

  // Sidewalks / curbs
  ctx.fillStyle = "#475569";
  ctx.fillRect(0, 0, 12, 256);
  ctx.fillRect(116, 0, 12, 256);

  // Double yellow center line
  ctx.fillStyle = "#eab308";
  ctx.fillRect(60, 0, 3, 256);
  ctx.fillRect(65, 0, 3, 256);

  // Dashed white lane dividers
  ctx.fillStyle = "#cbd5e1";
  for (let y = 8; y < 256; y += 36) {
    ctx.fillRect(34, y, 3, 18);
    ctx.fillRect(91, y, 3, 18);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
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
        Math.sin((u + v) * 8) * 0.2;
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
  tex.repeat.set(32, 32);
  return tex;
}
