"""
Three.js scene exporter.
Generates a complete self-contained HTML file with a live 3D
Three.js scene that works in ANY browser without Python.

Includes:
- Animated star (glowing sphere)
- Orbiting planets with atmosphere halos
- Nebula particle cloud
- Habitable zone ring
- Starfield background
- Click to inspect planet data
- Smooth camera orbit controls
"""

import json
import os
import numpy as np
from utils.config import THREEJS_DIR, CHART_DIR
from utils.logger import get_logger

log = get_logger("ThreeJS")


def export_threejs_scene(planets: list, lifecycles: dict,
                          star_data: dict = None) -> str:
    """
    Generate a complete Three.js HTML scene.
    Returns the path to the generated HTML file.
    """

    star = star_data or {
        "type":        "G-type",
        "mass_solar":  1.0,
        "temp_K":      5778,
        "luminosity":  1.0,
    }

    # Build planet data for JavaScript
    planet_js = []
    for i, p in enumerate(planets):
        orb   = float(p.get("orbit_AU", 1.0))
        mass  = float(p.get("mass_earth", 1.0))
        score = float(p.get("habitability_score", 0))
        water = float(p.get("water_fraction", 0))
        temp  = float(p.get("eq_temp_K", 288))
        o2    = float(p.get("O2_frac", 0))
        atm   = float(p.get("atm_pressure_kPa", 0))
        mag   = float(p.get("magnetic_field_uT", 0))
        in_hz = bool(p.get("in_habitable_zone", False))

        if score > 0.6:
            color = "0x00ff88"
        elif water > 0.3:
            color = "0x1e90ff"
        elif temp > 400:
            color = "0xff4400"
        elif temp < 200:
            color = "0x99ccff"
        else:
            color = "0xda70d6"

        planet_js.append({
            "name":       p.get("name", f"Planet-{i+1}"),
            "orbit":      round(orb * 15, 3),
            "radius":     round(max(0.4, min(mass ** 0.3 * 0.6, 2.5)), 3),
            "color":      color,
            "speed":      round(0.12 / max(orb ** 1.5, 0.01), 5),
            "hab":        score > 0.6,
            "score":      round(score, 3),
            "orbit_AU":   round(orb, 3),
            "mass":       round(mass, 2),
            "temp":       round(temp, 1),
            "water":      round(water * 100, 1),
            "o2":         round(o2 * 100, 2),
            "atm":        round(atm, 1),
            "mag":        round(mag, 1),
            "in_hz":      in_hz,
            "star_type":  p.get("star_type", "G-type"),
        })

    planet_json = json.dumps(planet_js, indent=2)

    star_color_hex = {
        "O-type":  "0x9bb0ff",
        "B-type":  "0xaabfff",
        "A-type":  "0xcad7ff",
        "F-type":  "0xfff4e8",
        "G-type":  "0xffd700",
        "K-type":  "0xffa500",
        "M-dwarf": "0xff4500",
    }.get(star["type"], "0xffd700")

    star_type   = star["type"]
    star_mass   = star["mass_solar"]
    star_temp   = star["temp_K"]
    n_planets   = len(planets)
    hz_inner_js = round(0.95 * 15, 2)
    hz_outer_js = round(1.67 * 15, 2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Artificial Planets - 3D Space Scene</title>
  <style>
    * {{
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }}

    body {{
      background: #000;
      overflow: hidden;
      font-family: 'Segoe UI', Arial, sans-serif;
    }}

    #canvas {{
      display: block;
    }}

    #header {{
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      padding: 12px 24px;
      background: linear-gradient(to bottom, rgba(0,0,0,0.9), transparent);
      display: flex;
      align-items: center;
      justify-content: space-between;
      pointer-events: none;
    }}

    #header h1 {{
      color: #00ff88;
      font-size: 18px;
      letter-spacing: 3px;
      font-weight: bold;
    }}

    #header p {{
      color: #aaa;
      font-size: 11px;
    }}

    #info-panel {{
      position: absolute;
      top: 70px;
      left: 20px;
      color: white;
      font-size: 12px;
      background: rgba(5, 5, 20, 0.88);
      padding: 16px;
      border-radius: 10px;
      border: 1px solid #00ff88;
      width: 220px;
    }}

    #info-panel h3 {{
      color: #ffd700;
      margin-bottom: 10px;
      font-size: 13px;
      letter-spacing: 1px;
    }}

    #info-panel .row {{
      display: flex;
      justify-content: space-between;
      margin: 4px 0;
      font-size: 11px;
    }}

    #info-panel .label {{
      color: #888;
    }}

    #info-panel .value {{
      color: #00ff88;
      font-weight: bold;
    }}

    #controls-panel {{
      position: absolute;
      top: 70px;
      right: 20px;
      color: #aaa;
      font-size: 11px;
      background: rgba(5, 5, 20, 0.85);
      padding: 14px;
      border-radius: 10px;
      border: 1px solid #333;
      width: 180px;
    }}

    #controls-panel h3 {{
      color: #ffd700;
      margin-bottom: 8px;
      font-size: 12px;
    }}

    #controls-panel .ctrl-row {{
      margin: 4px 0;
      font-size: 11px;
    }}

    #controls-panel .key {{
      color: white;
      font-weight: bold;
    }}

    #planet-panel {{
      position: absolute;
      bottom: 20px;
      left: 20px;
      color: white;
      font-size: 12px;
      background: rgba(5, 5, 20, 0.92);
      padding: 16px;
      border-radius: 10px;
      border: 1px solid #ffd700;
      width: 260px;
      display: none;
    }}

    #planet-panel h3 {{
      color: #ffd700;
      font-size: 14px;
      margin-bottom: 10px;
    }}

    #planet-panel .p-row {{
      display: flex;
      justify-content: space-between;
      margin: 5px 0;
      border-bottom: 1px solid #111;
      padding-bottom: 4px;
    }}

    #planet-panel .p-label {{
      color: #888;
      font-size: 11px;
    }}

    #planet-panel .p-value {{
      font-weight: bold;
      font-size: 11px;
    }}

    #legend {{
      position: absolute;
      bottom: 20px;
      right: 20px;
      background: rgba(5, 5, 20, 0.85);
      padding: 12px 16px;
      border-radius: 10px;
      border: 1px solid #333;
      font-size: 11px;
    }}

    #legend h3 {{
      color: #ffd700;
      margin-bottom: 8px;
      font-size: 12px;
    }}

    #legend .leg-row {{
      display: flex;
      align-items: center;
      margin: 4px 0;
      color: #ccc;
    }}

    #legend .dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-right: 8px;
      flex-shrink: 0;
    }}

    #fps {{
      position: absolute;
      bottom: 4px;
      left: 50%;
      transform: translateX(-50%);
      color: #333;
      font-size: 10px;
    }}
  </style>
</head>
<body>

<canvas id="canvas"></canvas>

<!-- Header -->
<div id="header">
  <div>
    <h1>ARTIFICIAL PLANETS</h1>
    <p>Physics-Informed ML Simulation &nbsp;|&nbsp; Three.js 3D Renderer</p>
  </div>
  <div style="text-align:right">
    <p style="color:#ffd700;font-size:13px">{star_type} Host Star</p>
    <p>M = {star_mass:.2f} M&#9737; &nbsp;|&nbsp; T = {star_temp:.0f} K &nbsp;|&nbsp; {n_planets} planets</p>
  </div>
</div>

<!-- System info panel -->
<div id="info-panel">
  <h3>SYSTEM INFO</h3>
  <div class="row"><span class="label">Star type</span><span class="value">{star_type}</span></div>
  <div class="row"><span class="label">Star mass</span><span class="value">{star_mass:.2f} M&#9737;</span></div>
  <div class="row"><span class="label">Star temp</span><span class="value">{star_temp:.0f} K</span></div>
  <div class="row"><span class="label">Planets</span><span class="value">{n_planets}</span></div>
  <div class="row"><span class="label">HZ inner</span><span class="value">0.95 AU</span></div>
  <div class="row"><span class="label">HZ outer</span><span class="value">1.67 AU</span></div>
  <hr style="border-color:#222;margin:10px 0">
  <div class="row"><span class="label">Click a planet</span><span class="value">for details</span></div>
</div>

<!-- Controls panel -->
<div id="controls-panel">
  <h3>CONTROLS</h3>
  <div class="ctrl-row"><span class="key">Left drag</span> — Rotate</div>
  <div class="ctrl-row"><span class="key">Right drag</span> — Pan</div>
  <div class="ctrl-row"><span class="key">Scroll</span> — Zoom</div>
  <div class="ctrl-row"><span class="key">Click</span> — Select planet</div>
  <div class="ctrl-row"><span class="key">Double click</span> — Reset view</div>
</div>

<!-- Planet detail panel (shown on click) -->
<div id="planet-panel">
  <h3 id="pp-name">Planet Name</h3>
  <div class="p-row"><span class="p-label">Orbit</span><span class="p-value" id="pp-orbit"></span></div>
  <div class="p-row"><span class="p-label">Mass</span><span class="p-value" id="pp-mass"></span></div>
  <div class="p-row"><span class="p-label">Temperature</span><span class="p-value" id="pp-temp"></span></div>
  <div class="p-row"><span class="p-label">Water coverage</span><span class="p-value" id="pp-water"></span></div>
  <div class="p-row"><span class="p-label">O2 fraction</span><span class="p-value" id="pp-o2"></span></div>
  <div class="p-row"><span class="p-label">Atm pressure</span><span class="p-value" id="pp-atm"></span></div>
  <div class="p-row"><span class="p-label">Magnetic field</span><span class="p-value" id="pp-mag"></span></div>
  <div class="p-row"><span class="p-label">In HZ</span><span class="p-value" id="pp-hz"></span></div>
  <div class="p-row"><span class="p-label">Habitability</span><span class="p-value" id="pp-score"></span></div>
  <div class="p-row"><span class="p-label">Status</span><span class="p-value" id="pp-status"></span></div>
</div>

<!-- Legend -->
<div id="legend">
  <h3>LEGEND</h3>
  <div class="leg-row"><div class="dot" style="background:#ffd700"></div> Host Star</div>
  <div class="leg-row"><div class="dot" style="background:#00ff88"></div> Habitable planet</div>
  <div class="leg-row"><div class="dot" style="background:#1e90ff"></div> Ocean world</div>
  <div class="leg-row"><div class="dot" style="background:#ff4400"></div> Too hot</div>
  <div class="leg-row"><div class="dot" style="background:#99ccff"></div> Too cold</div>
  <div class="leg-row"><div class="dot" style="background:#da70d6"></div> Other</div>
  <div class="leg-row"><div class="dot" style="background:#00ff44;border-radius:0"></div> Habitable Zone</div>
</div>

<div id="fps"></div>

<!-- Three.js CDN -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>

<script>
"use strict";

// ================================================================
//  SCENE SETUP
// ================================================================
const canvas   = document.getElementById("canvas");
const renderer = new THREE.WebGLRenderer({{ canvas: canvas, antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene  = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(
  60,
  window.innerWidth / window.innerHeight,
  0.01,
  50000
);
camera.position.set(0, 80, 150);

// Fog for depth
scene.fog = new THREE.FogExp2(0x000005, 0.0012);


// ================================================================
//  LIGHTING
// ================================================================
scene.add(new THREE.AmbientLight(0x101025, 0.8));

const starLight = new THREE.PointLight(parseInt("{star_color_hex}"), 4.0, 800);
starLight.position.set(0, 0, 0);
scene.add(starLight);

const fillLight = new THREE.DirectionalLight(0x112244, 0.3);
fillLight.position.set(-100, 50, -100);
scene.add(fillLight);


// ================================================================
//  STARFIELD BACKGROUND
// ================================================================
(function buildStarfield() {{
  const n   = 12000;
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {{
    const r     = 800 + Math.random() * 4000;
    const theta = Math.random() * Math.PI * 2;
    const phi   = Math.acos(2 * Math.random() - 1);
    pos[i*3]   = r * Math.sin(phi) * Math.cos(theta);
    pos[i*3+1] = r * Math.sin(phi) * Math.sin(theta);
    pos[i*3+2] = r * Math.cos(phi);

    // Star colours: white, blue-white, yellow, orange
    const rnd = Math.random();
    if (rnd < 0.6) {{
      col[i*3]=1; col[i*3+1]=1; col[i*3+2]=1;
    }} else if (rnd < 0.75) {{
      col[i*3]=0.7; col[i*3+1]=0.8; col[i*3+2]=1;
    }} else if (rnd < 0.88) {{
      col[i*3]=1; col[i*3+1]=0.95; col[i*3+2]=0.6;
    }} else {{
      col[i*3]=1; col[i*3+1]=0.6; col[i*3+2]=0.3;
    }}
  }}

  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color",    new THREE.BufferAttribute(col, 3));

  scene.add(new THREE.Points(geo, new THREE.PointsMaterial({{
    size: 0.8,
    vertexColors: true,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.85,
  }})));
}})();


// ================================================================
//  NEBULA PARTICLE CLOUD
// ================================================================
(function buildNebula() {{
  const n   = 8000;
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {{
    const spread = 400;
    pos[i*3]   = (Math.random() - 0.5) * spread;
    pos[i*3+1] = (Math.random() - 0.5) * spread * 0.2;
    pos[i*3+2] = (Math.random() - 0.5) * spread;

    // Purple / blue / pink nebula colours
    const t = Math.random();
    col[i*3]   = 0.3 + t * 0.5;
    col[i*3+1] = 0.05 + t * 0.15;
    col[i*3+2] = 0.5 + t * 0.5;
  }}

  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color",    new THREE.BufferAttribute(col, 3));

  scene.add(new THREE.Points(geo, new THREE.PointsMaterial({{
    size: 2.0,
    vertexColors: true,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.18,
  }})));
}})();


// ================================================================
//  HOST STAR
// ================================================================
const starGroup = new THREE.Group();
scene.add(starGroup);

// Core sphere
const starMesh = new THREE.Mesh(
  new THREE.SphereGeometry(6, 64, 64),
  new THREE.MeshBasicMaterial({{ color: parseInt("{star_color_hex}") }})
);
starGroup.add(starMesh);

// Inner glow (additive blending sphere)
const glowInner = new THREE.Mesh(
  new THREE.SphereGeometry(7.5, 32, 32),
  new THREE.MeshBasicMaterial({{
    color: parseInt("{star_color_hex}"),
    transparent: true,
    opacity: 0.25,
    side: THREE.BackSide,
  }})
);
starGroup.add(glowInner);

// Outer glow (large sprite)
function makeGlowSprite(color, size, opacity) {{
  const c    = document.createElement("canvas");
  c.width    = 256;
  c.height   = 256;
  const ctx  = c.getContext("2d");
  const grad = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
  grad.addColorStop(0,    color.replace(")", ",1.0)").replace("rgb","rgba"));
  grad.addColorStop(0.15, color.replace(")", ",0.6)").replace("rgb","rgba"));
  grad.addColorStop(0.4,  color.replace(")", ",0.15)").replace("rgb","rgba"));
  grad.addColorStop(1,    "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);
  const tex    = new THREE.CanvasTexture(c);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({{
    map: tex,
    transparent: true,
    opacity: opacity,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  }}));
  sprite.scale.set(size, size, 1);
  return sprite;
}}

starGroup.add(makeGlowSprite("rgb(255,220,100)", 60,  0.6));
starGroup.add(makeGlowSprite("rgb(255,180,50)",  120, 0.25));
starGroup.add(makeGlowSprite("rgb(255,140,20)",  220, 0.10));


// ================================================================
//  HABITABLE ZONE RINGS
// ================================================================
[{hz_inner_js}, {hz_outer_js}].forEach(function(r, idx) {{
  const geo = new THREE.RingGeometry(r - 0.15, r + 0.15, 256);
  const mat = new THREE.MeshBasicMaterial({{
    color: 0x00ff44,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: idx === 0 ? 0.45 : 0.25,
  }});
  const ring = new THREE.Mesh(geo, mat);
  ring.rotation.x = Math.PI / 2;
  scene.add(ring);
}});

// HZ fill band
const hzBandGeo = new THREE.RingGeometry({hz_inner_js}, {hz_outer_js}, 256);
const hzBandMat = new THREE.MeshBasicMaterial({{
  color: 0x00ff44,
  side: THREE.DoubleSide,
  transparent: true,
  opacity: 0.04,
}});
const hzBand = new THREE.Mesh(hzBandGeo, hzBandMat);
hzBand.rotation.x = Math.PI / 2;
scene.add(hzBand);


// ================================================================
//  PLANETS
// ================================================================
const planetsData  = {planet_json};
const planetMeshes = [];
const angles       = planetsData.map(() => Math.random() * Math.PI * 2);
const inclinations = planetsData.map(() => (Math.random() - 0.5) * 0.2);

planetsData.forEach(function(p, i) {{

  // Orbit path ring
  const orbitGeo = new THREE.RingGeometry(p.orbit - 0.08, p.orbit + 0.08, 256);
  const orbitMat = new THREE.MeshBasicMaterial({{
    color: 0xffffff,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.12,
  }});
  const orbitRing = new THREE.Mesh(orbitGeo, orbitMat);
  orbitRing.rotation.x = Math.PI / 2;
  scene.add(orbitRing);

  // Planet body
  const pGeo = new THREE.SphereGeometry(p.radius, 48, 48);
  const pMat = new THREE.MeshPhongMaterial({{
    color:     parseInt(p.color),
    shininess: p.hab ? 80 : 30,
    emissive:  p.hab ? new THREE.Color(0x003311) : new THREE.Color(0x000000),
    specular:  new THREE.Color(0x333333),
  }});
  const pMesh = new THREE.Mesh(pGeo, pMat);
  pMesh.userData = p;
  scene.add(pMesh);
  planetMeshes.push(pMesh);

  // Atmosphere halo for habitable planets
  if (p.hab || p.water > 20) {{
    const haloColor = p.hab ? 0x00ff88 : 0x1e90ff;
    const haloMesh  = new THREE.Mesh(
      new THREE.SphereGeometry(p.radius * 1.18, 32, 32),
      new THREE.MeshBasicMaterial({{
        color: haloColor,
        transparent: true,
        opacity: 0.08,
        side: THREE.BackSide,
        depthWrite: false,
      }})
    );
    pMesh.add(haloMesh);
  }}

  // Name label sprite
  const lblC   = document.createElement("canvas");
  lblC.width   = 320;
  lblC.height  = 56;
  const lCtx   = lblC.getContext("2d");
  lCtx.fillStyle    = p.hab ? "rgba(0,255,136,0.85)" : "rgba(255,255,255,0.75)";
  lCtx.font         = "bold 18px Segoe UI, Arial";
  lCtx.textAlign    = "center";
  lCtx.textBaseline = "middle";
  lCtx.fillText(p.name, 160, 28);

  const lblSprite = new THREE.Sprite(new THREE.SpriteMaterial({{
    map: new THREE.CanvasTexture(lblC),
    transparent: true,
    depthWrite: false,
  }}));
  lblSprite.scale.set(10, 1.8, 1);
  lblSprite.position.set(0, p.radius + 2.2, 0);
  pMesh.add(lblSprite);
}});


// ================================================================
//  CAMERA CONTROLS (mouse orbit)
// ================================================================
let isDragging   = false;
let isRightDrag  = false;
let prevMouseX   = 0;
let prevMouseY   = 0;
let camTheta     = 0.4;
let camPhi       = 0.35;
let camDist      = 150;
let camTargetX   = 0;
let camTargetY   = 0;

canvas.addEventListener("mousedown", function(e) {{
  isDragging  = true;
  isRightDrag = (e.button === 2);
  prevMouseX  = e.clientX;
  prevMouseY  = e.clientY;
}});

canvas.addEventListener("contextmenu", function(e) {{ e.preventDefault(); }});

window.addEventListener("mousemove", function(e) {{
  if (!isDragging) return;
  const dx = (e.clientX - prevMouseX) * 0.006;
  const dy = (e.clientY - prevMouseY) * 0.006;

  if (isRightDrag) {{
    camTargetX -= dx * camDist * 0.4;
    camTargetY += dy * camDist * 0.4;
  }} else {{
    camTheta += dx;
    camPhi    = Math.max(0.05, Math.min(Math.PI * 0.48, camPhi + dy));
  }}

  prevMouseX = e.clientX;
  prevMouseY = e.clientY;
}});

window.addEventListener("mouseup",    function() {{ isDragging = false; }});
window.addEventListener("mouseleave", function() {{ isDragging = false; }});

canvas.addEventListener("wheel", function(e) {{
  e.preventDefault();
  camDist = Math.max(15, Math.min(800, camDist + e.deltaY * 0.15));
}}, {{ passive: false }});

canvas.addEventListener("dblclick", function() {{
  camTheta   = 0.4;
  camPhi     = 0.35;
  camDist    = 150;
  camTargetX = 0;
  camTargetY = 0;
}});

// Touch support
let lastTouchDist = 0;
canvas.addEventListener("touchstart", function(e) {{
  if (e.touches.length === 2) {{
    lastTouchDist = Math.hypot(
      e.touches[0].clientX - e.touches[1].clientX,
      e.touches[0].clientY - e.touches[1].clientY
    );
  }} else {{
    isDragging = true;
    prevMouseX = e.touches[0].clientX;
    prevMouseY = e.touches[0].clientY;
  }}
}}, {{ passive: true }});

canvas.addEventListener("touchmove", function(e) {{
  if (e.touches.length === 2) {{
    const dist = Math.hypot(
      e.touches[0].clientX - e.touches[1].clientX,
      e.touches[0].clientY - e.touches[1].clientY
    );
    camDist = Math.max(15, Math.min(800, camDist - (dist - lastTouchDist) * 0.5));
    lastTouchDist = dist;
  }} else if (isDragging) {{
    const dx = (e.touches[0].clientX - prevMouseX) * 0.006;
    const dy = (e.touches[0].clientY - prevMouseY) * 0.006;
    camTheta += dx;
    camPhi    = Math.max(0.05, Math.min(Math.PI * 0.48, camPhi + dy));
    prevMouseX = e.touches[0].clientX;
    prevMouseY = e.touches[0].clientY;
  }}
}}, {{ passive: true }});

canvas.addEventListener("touchend", function() {{ isDragging = false; }});


// ================================================================
//  PLANET CLICK SELECTION
// ================================================================
const raycaster = new THREE.Raycaster();
const mouse     = new THREE.Vector2();

canvas.addEventListener("click", function(e) {{
  mouse.x =  (e.clientX / window.innerWidth)  * 2 - 1;
  mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);

  const hits = raycaster.intersectObjects(planetMeshes);
  if (hits.length > 0) {{
    const p   = hits[0].object.userData;
    const hab = p.hab;
    const panel = document.getElementById("planet-panel");

    document.getElementById("pp-name").textContent   = p.name;
    document.getElementById("pp-orbit").textContent  = p.orbit_AU + " AU";
    document.getElementById("pp-mass").textContent   = p.mass + " M-Earth";
    document.getElementById("pp-temp").textContent   = p.temp + " K";
    document.getElementById("pp-water").textContent  = p.water + "%";
    document.getElementById("pp-o2").textContent     = p.o2 + "%";
    document.getElementById("pp-atm").textContent    = p.atm + " kPa";
    document.getElementById("pp-mag").textContent    = p.mag + " uT";
    document.getElementById("pp-hz").textContent     = p.in_hz ? "YES" : "NO";
    document.getElementById("pp-score").textContent  = (p.score * 100).toFixed(1) + "%";

    const statusEl = document.getElementById("pp-status");
    if (hab) {{
      statusEl.textContent  = "POTENTIALLY HABITABLE";
      statusEl.style.color  = "#00ff88";
    }} else {{
      statusEl.textContent  = "Not habitable";
      statusEl.style.color  = "#ff6347";
    }}

    panel.style.display = "block";
  }} else {{
    document.getElementById("planet-panel").style.display = "none";
  }}
}});


// ================================================================
//  WINDOW RESIZE
// ================================================================
window.addEventListener("resize", function() {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});


// ================================================================
//  ANIMATION LOOP
// ================================================================
const clock  = new THREE.Clock();
let   frames = 0;
let   fpsTime = 0;

function animate() {{
  requestAnimationFrame(animate);

  const delta = clock.getDelta();
  const elapsed = clock.getElapsedTime();

  // FPS counter
  frames++;
  fpsTime += delta;
  if (fpsTime >= 1.0) {{
    document.getElementById("fps").textContent = frames + " fps";
    frames  = 0;
    fpsTime = 0;
  }}

  // Orbit planets
  planetsData.forEach(function(p, i) {{
    angles[i] += p.speed * delta;
    const inc = inclinations[i];
    planetMeshes[i].position.set(
      Math.cos(angles[i]) * p.orbit,
      Math.sin(inc) * Math.cos(angles[i]) * p.orbit * 0.05,
      Math.sin(angles[i]) * p.orbit
    );
    // Planet self-rotation
    planetMeshes[i].rotation.y += delta * 0.4;
  }});

  // Star pulse animation
  const pulse = 1.0 + 0.04 * Math.sin(elapsed * 1.8);
  starMesh.scale.setScalar(pulse);
  glowInner.scale.setScalar(pulse);
  starLight.intensity = 3.5 + 0.5 * Math.sin(elapsed * 1.3);

  // Camera position from spherical coordinates
  camera.position.set(
    camTargetX + camDist * Math.sin(camPhi) * Math.cos(camTheta),
    camTargetY + camDist * Math.cos(camPhi),
    camDist * Math.sin(camPhi) * Math.sin(camTheta)
  );
  camera.lookAt(camTargetX, camTargetY, 0);

  renderer.render(scene, camera);
}}

animate();
</script>
</body>
</html>"""

    path = os.path.join(THREEJS_DIR, "artificial_planets_3d.html")
    os.makedirs(THREEJS_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

    log.info(f"Three.js scene exported -> {path}")
    return path