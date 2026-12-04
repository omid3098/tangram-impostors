import * as THREE from 'three';
import type { SpeciesId } from './types';

const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
const tau = Math.PI * 2;
const golden = Math.PI * (3 - Math.sqrt(5));

export function createProceduralTree(species: SpeciesId): {
  group: THREE.Group;
  triangleCount: number;
  radius: number;
  groundY: number;
} {
  let seed = { broadleaf: 74372, conifer: 14703, windswept: 21679 }[species];
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const positions: number[] = [],
    colors: number[] = [],
    normals: number[] = [];
  const color = (hex: number) => new THREE.Color(hex);
  const bark = color(species === 'windswept' ? 0x806950 : 0x674b36);
  const cool = color(species === 'conifer' ? 0x215448 : species === 'broadleaf' ? 0x3e713f : 0x395d46);
  const warm = color(species === 'conifer' ? 0x69975b : species === 'broadleaf' ? 0xb5c863 : 0x9aa85f);
  const normal = new THREE.Vector3(),
    edge = new THREE.Vector3();
  function face(a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, tint: THREE.Color) {
    normal.subVectors(b, a).cross(edge.subVectors(c, a)).normalize();
    positions.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
    for (let i = 0; i < 3; i++) {
      colors.push(tint.r, tint.g, tint.b);
      normals.push(normal.x, normal.y, normal.z);
    }
  }
  function wood(path: THREE.Vector3[], widths: number[], sides = 6) {
    let prev: THREE.Vector3[] = [];
    const axis = path[path.length - 1].clone().sub(path[0]).normalize();
    const cross = (Math.abs(axis.z) < 0.85 ? v(0, 0, 1) : v(1, 0, 0)).cross(axis).normalize();
    const bitangent = axis.clone().cross(cross);
    const grooves = Array.from({ length: sides }, () => 0.85 + 0.3 * random());
    for (let j = 0; j < path.length; j++) {
      const ring = grooves.map((g, i) => {
        const a = (i * tau) / sides + 0.11 * Math.sin(j * 0.83);
        const p = path[j]
          .clone()
          .addScaledVector(cross, Math.cos(a) * widths[j] * g)
          .addScaledVector(bitangent, Math.sin(a) * widths[j] * g);
        if (path[j].y === 0) p.y = 0;
        return p;
      });
      if (j)
        for (let i = 0; i < sides; i++) {
          const n = (i + 1) % sides;
          const tint = bark.clone().multiplyScalar(grooves[i] * (0.79 + 0.16 * random() + j * 0.05));
          face(prev[i], prev[n], ring[i], tint);
          face(prev[n], ring[n], ring[i], tint);
        }
      prev = ring;
    }
  }
  // Lobed twig clusters have a dark underside and individual folded leaf tips breaking their outline.
  function leafCluster(center: THREE.Vector3, rx: number, ry: number, rz: number, shade: number) {
    const sides = 9,
      spin = random() * tau;
    const top = center.clone().add(v(0.1 * rx, ry, -0.1 * rz));
    const bottom = center.clone().add(v(-0.15 * rx, -0.76 * ry, 0.09 * rz));
    const rings = [0, 1, 2].map((j) =>
      Array.from({ length: sides }, (_, i) => {
        const a = spin + ((i + (j % 2) * 0.34) * tau) / sides;
        const r = (0.76 + 0.34 * random()) * [0.69, 1, 0.77][j];
        return center
          .clone()
          .add(
            v(
              Math.cos(a) * r * rx,
              ([-0.51, 0, 0.54][j] + (random() - 0.5) * 0.49) * ry,
              Math.sin(a) * r * rz
            )
          );
      })
    );
    const base = cool.clone().lerp(warm, shade);
    for (let i = 0; i < sides; i++) {
      const n = (i + 1) % sides;
      face(bottom, rings[0][i], rings[0][n], base.clone().multiplyScalar(0.62 + 0.16 * random()));
      for (let j = 0; j < 2; j++) {
        const tint = base.clone().multiplyScalar(0.76 + 0.22 * j + 0.21 * random());
        face(rings[j][i], rings[j + 1][i], rings[j][n], tint);
        face(rings[j][n], rings[j + 1][i], rings[j + 1][n], tint.clone().multiplyScalar(0.94));
      }
      face(top, rings[2][n], rings[2][i], base.clone().multiplyScalar(1.05 + 0.19 * random()));
      const root = rings[(i % 2) + 1][i],
        a = spin + (i * tau) / sides;
      const tip = root
        .clone()
        .add(v(rx * 0.36 * Math.cos(a), ry * (0.03 + 0.25 * random()), rz * 0.36 * Math.sin(a)));
      const mid = root.clone().lerp(tip, 0.51);
      const side = v(-rx * 0.12 * Math.sin(a), -ry * 0.16, rz * 0.12 * Math.cos(a));
      const other = mid.clone().sub(side);
      other.y -= ry * 0.24;
      face(root, mid.clone().add(side), tip, base);
      face(root, tip, other, base.clone().lerp(warm, 0.22));
      if (i % 2 === 1) {
        const bud = rings[2][n],
          twig = bud.clone().add(v(0.18 * rx * Math.cos(a), ry * 0.25, 0.18 * rz * Math.sin(a)));
        face(root, bud, twig, base.clone().lerp(warm, 0.24));
        face(root, twig, top, base.clone().multiplyScalar(1.09));
      }
    }
  }
  if (species === 'conifer') {
    const spine = (y: number) => v(0.055 * y * y - 0.032 * Math.sin(y * 4), y, -0.027 * y * y);
    wood([0, 0.17, 0.62, 1.22, 1.72, 2.1].map(spine), [0.088, 0.068, 0.052, 0.033, 0.019, 0.003], 9);
    for (let tier = 0; tier < 12; tier++) {
      const y = 0.37 + tier * 0.146,
        length = 0.69 * (1 - tier / 12) ** 0.79;
      const boughs = tier < 7 ? 8 : 6;
      for (let k = 0; k < boughs; k++) {
        const a = golden * tier + (tau * (k + 0.19 * random())) / boughs;
        const dir = v(Math.cos(a), 0, Math.sin(a));
        const side = v(-dir.z, 0, dir.x);
        const base = spine(y + (random() - 0.5) * 0.087);
        const span = length * (0.86 + 0.25 * random()) * (1 + 0.1 * dir.x);
        // A feathered branch: drooping outer needles rise again at their terminal bud.
        const ridge = (t: number) =>
          base
            .clone()
            .addScaledVector(dir, t * span)
            .addScaledVector(side, Math.sin(t * 3) * span * 0.075)
            .add(v(0, span * (0.21 - 0.47 * t + 0.18 * t * t), 0));
        const tint = cool.clone().lerp(warm, 0.11 + 0.27 * random() + (0.21 * tier) / 12);
        for (let j = 0; j < 5; j++) {
          const t = j / 5,
            start = ridge(t),
            end = ridge(t + 0.2);
          for (const sign of [-1, 1]) {
            const reach = span * (0.31 - 0.23 * t) * (0.86 + 0.24 * random());
            const fan = ridge(t + 0.12).addScaledVector(side, sign * reach);
            fan.y -= reach * 0.53;
            const ridgelet = start.clone().lerp(fan, 0.55);
            ridgelet.y += reach * 0.19;
            const point = fan.clone().addScaledVector(dir, reach * 0.46);
            const needle = end.clone().addScaledVector(side, sign * reach * 0.68);
            needle.y -= reach * 0.37;
            face(start, ridgelet, end, tint);
            face(end, ridgelet, needle, tint.clone().multiplyScalar(0.89 + 0.17 * random()));
            face(ridgelet, point, needle, tint.clone().lerp(warm, 0.14));
            face(start, fan, ridgelet, tint.clone().multiplyScalar(0.84));
            face(fan, point, ridgelet, tint);
            if (j === 1 || j === 3) {
              const trailing = needle.clone().addScaledVector(dir, reach * 0.25);
              trailing.y -= reach * 0.57;
              face(ridgelet, needle, trailing, tint.clone().multiplyScalar(0.82));
            }
          }
        }
      }
    }
    leafCluster(spine(2.04), 0.026, 0.111, 0.035, 0.43);
  } else {
    const coastal = species === 'windswept';
    const spine = coastal
      ? [
          v(0.16, 0, -0.02),
          v(0.07, 0.23, -0.065),
          v(-0.28, 0.53, 0),
          v(-0.46, 0.79, 0.08),
          v(-0.28, 0.99, 0.06),
          v(-0.17, 1.27, 0),
        ]
      : [
          v(0, 0, 0),
          v(0.016, 0.35, 0.03),
          v(-0.04, 0.68, 0.02),
          v(0.025, 0.96, -0.03),
          v(-0.04, 1.31, -0.01),
          v(0.07, 1.64, 0.04),
        ];
    wood(spine, [0.116, 0.076, 0.059, 0.051, 0.035, 0.007], 11);
    for (let i = 0; i < 6; i++) {
      const a = i * golden,
        outside = spine[0].clone().add(v(0.18 * Math.cos(a), 0, 0.18 * Math.sin(a)));
      wood(
        [outside, spine[0].clone().lerp(spine[1], 0.18), spine[0].clone().lerp(spine[1], 0.65)],
        [0.009, 0.052, 0.037],
        5
      );
    }
    const limbs = coastal ? 11 : 13;
    for (let i = 0; i < limbs; i++) {
      const a = i * golden + random() * 0.27;
      const level = i / (limbs - 1),
        root = spine[2 + Math.floor(level * 2)];
      const radius = (0.63 - 0.36 * level) * (0.85 + 0.27 * random());
      let end = v(Math.cos(a) * radius + 0.07, 1.15 + 0.62 * level, Math.sin(a) * radius);
      if (coastal) {
        end = v(-0.38 + 0.48 * Math.cos(a), 1.08 + 0.24 * level, 0.38 * Math.sin(a));
        if (i % 4 === 0) end.set(0.5 + 0.7 * (1 - level), 1.01 + 0.08 * level, 0.16 * Math.sin(a));
      }
      const bend = root.clone().lerp(end, 0.43);
      bend.y += coastal && i % 4 === 0 ? 0.095 : -0.12;
      bend.z += 0.07 * Math.sin(a);
      const fork = bend.clone().lerp(end, 0.64);
      fork.y += 0.055;
      wood([root, bend, fork, end], [0.052 - 0.015 * level, 0.039, 0.025, 0.009]);
      for (let j = 0; j < 4; j++) {
        const b = a + j * golden,
          s = j === 0 ? 0.03 : 0.13 + 0.055 * random();
        const tip = end
          .clone()
          .add(v(Math.cos(b) * s, j === 0 ? 0.14 : (random() - 0.4) * 0.17, Math.sin(b) * s));
        wood([fork, tip], [0.019, 0.005], 4);
        const scale = 0.145 + 0.075 * random();
        leafCluster(
          tip,
          scale * (coastal ? 1.39 : 1.04),
          scale * (coastal ? 0.53 : 0.88),
          scale * (coastal ? 0.83 : 1),
          0.13 + 0.39 * random() + 0.2 * level
        );
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.computeBoundingBox();
  const bounds = geo.boundingBox!,
    center = bounds.getCenter(new THREE.Vector3());
  const groundY = -0.94;
  let radius = 0;
  // Solve |p - center| = R with center.y = baseY - groundY*R. A uniform scale preserves the boughs.
  for (let i = 0; i < positions.length; i += 3) {
    const y = positions[i + 1] - bounds.min.y,
      dx = positions[i] - center.x,
      dz = positions[i + 2] - center.z;
    const horizontal = dx * dx + dz * dz,
      denominator = Math.sqrt(y * y + (1 - groundY * groundY) * horizontal) - groundY * y;
    if (denominator > 0) radius = Math.max(radius, (horizontal + y * y) / denominator);
  }
  center.y = bounds.min.y - groundY * radius;
  geo.translate(-center.x, -center.y, -center.z);
  geo.scale(1 / radius, 1 / radius, 1 / radius);
  geo.boundingSphere = new THREE.Sphere(v(0, 0, 0), 1);
  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 1,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geo, material);
  mesh.name = species;
  const group = new THREE.Group();
  group.add(mesh);
  return { group, triangleCount: positions.length / 9, radius: 1, groundY: geo.boundingBox!.min.y };
}
