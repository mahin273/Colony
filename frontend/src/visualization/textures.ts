import * as THREE from "three";

export function createBuildingFacadeTextures(): {
  map: THREE.CanvasTexture;
  emissiveMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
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

  const normCanvas = document.createElement("canvas");
  normCanvas.width = w;
  normCanvas.height = h;
  const nctx = normCanvas.getContext("2d")!;

  // Smoked architectural sky-reflective glass gradient
  const glassGrad = ctx.createLinearGradient(0, 0, 0, h);
  glassGrad.addColorStop(0, "#3b5978");
  glassGrad.addColorStop(0.45, "#233952");
  glassGrad.addColorStop(1, "#162436");
  ctx.fillStyle = glassGrad;
  ctx.fillRect(0, 0, w, h);

  ectx.fillStyle = "#000000";
  ectx.fillRect(0, 0, w, h);

  nctx.fillStyle = "rgb(128,128,255)";
  nctx.fillRect(0, 0, w, h);

  const cols = 12;
  const rows = 32;
  const cw = w / cols;
  const rh = h / rows;

  for (let r = 0; r < rows; r++) {
    // Structural architectural spandrel band every floor
    ctx.fillStyle = r % 4 === 0 ? "#121a24" : "#1c2836";
    ctx.fillRect(0, r * rh, w, 6);

    nctx.fillStyle = "rgb(128,96,245)";
    nctx.fillRect(0, r * rh, w, 4);
    nctx.fillStyle = "rgb(128,162,245)";
    nctx.fillRect(0, r * rh + 4, w, 2);

    // Subtle interior horizontal shading variation per floor (coherent, no noisy speckles)
    const floorSeed = Math.sin(r * 17.3 + 2.1);
    const floorHasWarmLight = r % 5 === 1 || floorSeed > 0.68;

    for (let c = 0; c < cols; c++) {
      const bayX = c * cw;
      const winX = bayX + 2;
      const winY = r * rh + 6;
      const winW = cw - 3;
      const winH = rh - 7;

      // Clean glass reflection vertical subtle gradient per pane
      const suiteActive = floorHasWarmLight && ((c + r * 3) % 7 === 0 || (c + r * 3) % 7 === 1);
      if (suiteActive) {
        ctx.fillStyle = "#5c7a96";
        ectx.fillStyle = r % 2 === 0 ? "rgba(255, 224, 160, 0.78)" : "rgba(125, 211, 252, 0.55)";
        ectx.fillRect(winX + 2, winY + 2, winW - 4, winH - 4);
      } else {
        ctx.fillStyle = (c + r) % 3 === 0 ? "#2d4c6b" : "#1e354d";
      }
      ctx.fillRect(winX, winY, winW, winH);

      // Vertical anodized aluminum mullion + tangent bevel
      ctx.fillStyle = "#0e151f";
      ctx.fillRect(bayX, r * rh, 2, rh);
      nctx.fillStyle = "rgb(98,128,245)";
      nctx.fillRect(bayX, r * rh, 2, rh);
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

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.anisotropy = 8;

  return { map, emissiveMap, normalMap };
}

export function createRoadTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 512;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = "#18202c";
  ctx.fillRect(0, 0, 256, 512);

  for (let i = 0; i < 3200; i++) {
    const x = Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 1;
    const y = Math.abs(Math.sin(i * 78.233) * 23421.631) % 1;
    ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.03)" : "rgba(0,0,0,0.07)";
    ctx.fillRect(x * 256, y * 512, 2, 2);
  }

  // Concrete sidewalks & curbs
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

  // Dashed lane lines
  ctx.fillStyle = "#e2e8f0";
  for (let y = 12; y < 512; y += 52) {
    ctx.fillRect(70, y, 4, 24);
    ctx.fillRect(182, y, 4, 24);
  }

  // Zebra crosswalk at intersection edge
  ctx.fillStyle = "rgba(241, 245, 249, 0.78)";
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

export function createWaterNormalsTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(size, size);

  const hAt = (u: number, v: number) =>
    Math.sin(u * 2 + v * 1) * 0.45 +
    Math.cos(u * 3 - v * 2) * 0.35 +
    Math.sin(u * 5 + v * 6) * 0.2 +
    Math.cos(u * 9 - v * 7) * 0.1;

  const eps = (Math.PI * 2) / size;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;
      const dx = (hAt(u + eps, v) - hAt(u - eps, v)) * 1.4;
      const dy = (hAt(u, v + eps) - hAt(u, v - eps)) * 1.4;
      const nx = -dx;
      const ny = -dy;
      const nz = 1.0;
      const len = Math.hypot(nx, ny, nz);
      const idx = (y * size + x) * 4;
      img.data[idx] = Math.round(((nx / len) * 0.5 + 0.5) * 255);
      img.data[idx + 1] = Math.round(((ny / len) * 0.5 + 0.5) * 255);
      img.data[idx + 2] = Math.round(((nz / len) * 0.5 + 0.5) * 255);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  return tex;
}
