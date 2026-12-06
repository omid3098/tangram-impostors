// Offline Tangram row fitting. Search in byte coordinates; certify the decoded row in card UV.
export interface ClosedBox { x0: number; y0: number; x1: number; y1: number }
export interface FitWitness { x: number; y: number }
export interface AdaptiveFitOptions {
  minAngleDeg?: number
  smallerTriTolerance?: number
  speciesHint?: 'broadleaf' | 'conifer' | 'windswept'
  clearanceUv?: number
  uprightCard?: boolean
  witnessPoses?: readonly (readonly FitWitness[])[]
  incumbent?: Uint8Array
}
type Point = [number, number]
type Tri = [number, number, number]
type Count = 3 | 4 | 5 | 6
export interface AdaptiveFitResult {
  bytes: Uint8Array
  triCount: Count
  vertexCount: 5 | 6 | 7 | 8
  vertices: Point[]
  boundary: number[]
  triangles: Tri[]
  nominalArea: number
  minAngleDeg: number
  supportArea: number
  fitterExcessArea: number
  minClearanceUv: number
  valid: boolean
  /** Number of active triangles without a strictly interior witness; zero if none were supplied. */
  emptyTriangleCount: number
}

const scale = 170
const fromByte = (q: number) => -0.25 + q / scale
const toByte = (x: number) => (x + 0.25) * scale
const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x))
const cross = (a: Point, b: Point, c: Point) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
function area(p: readonly Point[]) {
  let twice = 0
  for (let i = 1; i + 1 < p.length; i++) twice += cross(p[0], p[i], p[i + 1])
  return twice / 2
}
function validBox(b: ClosedBox) {
  return Number.isFinite(b.x0) && Number.isFinite(b.y0) && Number.isFinite(b.x1) &&
    Number.isFinite(b.y1) && b.x0 <= b.x1 && b.y0 <= b.y1
}

// Binary64 values are integers in units of 2^-1074. Exact arithmetic is only needed
// when the fast orientation bound straddles zero (touching or almost-collinear input).
const bits = new DataView(new ArrayBuffer(8))
function dyadic(x: number): bigint {
  bits.setFloat64(0, x)
  const u = bits.getBigUint64(0), e = Number((u >> 52n) & 2047n)
  const fraction = u & ((1n << 52n) - 1n)
  const mag = e ? ((1n << 52n) + fraction) << BigInt(e - 1) : fraction
  return x < 0 ? -mag : mag
}
function exactCross(a: Point, b: Point, x: number, y: number) {
  const ax = dyadic(a[0]), ay = dyadic(a[1])
  return (dyadic(b[0]) - ax) * (dyadic(y) - ay) - (dyadic(b[1]) - ay) * (dyadic(x) - ax)
}
const eps = Number.EPSILON
const errDet = (u: number, v: number) => (Math.abs(u) + Math.abs(v)) * (8 * eps) + 8 * Number.MIN_VALUE
export function orientation(a: Point, b: Point, x: number, y: number) {
  const u = (b[0] - a[0]) * (y - a[1]), v = (b[1] - a[1]) * (x - a[0])
  const d = u - v
  if (Math.abs(d) > errDet(u, v)) return Math.sign(d)
  const exact = exactCross(a, b, x, y)
  return exact > 0n ? 1 : exact < 0n ? -1 : 0
}
const signAt = (a: Point, b: Point, c: Point) => orientation(a, b, c[0], c[1])
function simple(p: readonly Point[], sign: (a: Point, b: Point, c: Point) => number) {
  const n = p.length
  for (let i = 0; i < n; i++) {
    const a = p[i], b = p[(i + 1) % n], prev = p[(i + n - 1) % n]
    if (a[0] === b[0] && a[1] === b[1]) return false
    // Consecutive collinear edges are allowed only if they continue in the same direction.
    if (sign(prev, a, b) === 0 &&
      ((prev[0] - a[0]) * (b[0] - a[0]) > 0 || (prev[1] - a[1]) * (b[1] - a[1]) > 0)) return false
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue
      const c = p[j], d = p[(j + 1) % n]
      if (Math.max(a[0], b[0]) < Math.min(c[0], d[0]) || Math.max(c[0], d[0]) < Math.min(a[0], b[0]) ||
          Math.max(a[1], b[1]) < Math.min(c[1], d[1]) || Math.max(c[1], d[1]) < Math.min(a[1], b[1])) continue
      if (Math.sign(sign(a, b, c)) * Math.sign(sign(a, b, d)) <= 0 &&
          Math.sign(sign(c, d, a)) * Math.sign(sign(c, d, b)) <= 0) return false
    }
  }
  return true
}

// Opposite half-edges cancel. A simple boundary plus positively wound triangles
// proves exact tiling: the sum of their winding numbers is the boundary winding.
function meshBoundary(vertices: readonly Point[], triangles: readonly Tri[]): number[] | null {
  const n = vertices.length
  if (n < 3 || triangles.length !== n - 2 || vertices.some(p => !p || !p.every(Number.isFinite))) return null
  const edges = new Int8Array(n * n)
  for (const tri of triangles) {
    if (tri.length !== 3 || tri.some(i => !Number.isInteger(i) || i < 0 || i >= n)) return null
    if (signAt(vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]) <= 0) return null
    for (let j = 0; j < 3; j++) {
      const a = tri[j], b = tri[(j + 1) % 3]
      if (edges[a * n + b]) return null
      edges[a * n + b] = 1
    }
  }
  const next = new Int32Array(n).fill(-1)
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
    if (!edges[a * n + b] || edges[b * n + a]) continue
    if (next[a] !== -1) return null
    next[a] = b
  }
  const boundary: number[] = []
  let at = 0
  do {
    if (at < 0 || boundary.length >= n) return null
    boundary.push(at)
    at = next[at]
  } while (at !== 0)
  return boundary.length === n && simple(boundary.map(i => vertices[i]), signAt) ? boundary : null
}

/** Encode faces in any order, including triangulations without a common fan vertex. */
export function encodeAdaptiveMesh(vertices: readonly Point[], faces: readonly Tri[]) {
  const q = vertices.map(([x, y]): Point => [Math.round(toByte(x)), Math.round(toByte(y))])
  if (q.length < 5 || q.length > 8 || q.some(p => p.some(x => !Number.isInteger(x) || x < 0 || x > 255)))
    throw new RangeError('Vertex outside the Tangram byte lattice')
  if (!meshBoundary(q, faces)) throw new Error('Invalid Tangram triangulation')
  // The runtime encoder breaks ties by removing the first available ear in face order.
  const pending = faces.slice(), uses = Array<number>(q.length).fill(0), ears: Tri[] = []
  for (const face of faces) for (const v of face) uses[v]++
  while (pending.length > 1) {
    const i = pending.findIndex(tri => tri.some(v => uses[v] === 1))
    if (i < 0) throw new Error('Disconnected Tangram ears')
    const [tri] = pending.splice(i, 1), k = tri.findIndex(v => uses[v] === 1)
    ears.push([tri[(k + 2) % 3], tri[(k + 1) % 3], tri[k]])
    for (const v of tri) uses[v]--
  }
  const bytes = new Uint8Array(20), order = [...pending[0]]
  let word = faces.length - 3
  for (const [a, b, v] of ears.reverse()) {
    word |= (order.indexOf(a) | order.indexOf(b) << 3) << (2 + 6 * (order.length - 3))
    order.push(v)
  }
  order.forEach((v, i) => bytes.set(q[v], 2 * i))
  new DataView(bytes.buffer).setUint32(16, word >>> 0, true)
  return bytes
}

export function decodeAdaptiveMesh(bytes: Uint8Array) {
  if (bytes.length !== 20) throw new RangeError('Expected one 20-byte Tangram row')
  const word = new DataView(bytes.buffer, bytes.byteOffset, 20).getUint32(16, true)
  if (word === 0xffffffff) throw new Error('Invalid Tangram sentinel')
  const triCount = ((word & 3) + 3) as Count, vertexCount = (triCount + 2) as 5 | 6 | 7 | 8
  if ((triCount < 6 && word >>> (2 + 6 * (triCount - 1))) || bytes.subarray(vertexCount * 2, 16).some(v => v !== 0))
    throw new Error('Nonzero reserved Tangram bits or coordinates')
  const vertices = Array.from({length: vertexCount}, (_, i): Point => [fromByte(bytes[i * 2]), fromByte(bytes[i * 2 + 1])])
  const triangles: Tri[] = [[0, 1, 2]], boundary = [0, 1, 2]
  for (let i = 3; i < vertexCount; i++) {
    const pair = word >>> (2 + 6 * (i - 3)) & 63, a = pair & 7, b = pair >> 3, at = boundary.indexOf(a)
    if (at < 0 || boundary[(at + 1) % boundary.length] !== b) throw new Error('Invalid Tangram parent edge')
    triangles.push([b, a, i])
    boundary.splice(at + 1, 0, i)
  }
  if (!meshBoundary(vertices, triangles)) throw new Error('Invalid decoded Tangram tiling')
  return {vertices, triangles, boundary, triCount, vertexCount}
}

// Conservative binary64 lower bounds. The exact branch normalizes a positive ratio
// of BigInts in subnormal units, rounding down to at most 53 significant bits.
function lowerRatio(n: bigint, d: bigint) {
  const shift = Math.max(0, n.toString(2).length - d.toString(2).length - 52)
  return Number((n >> BigInt(shift)) / d) * 2 ** (shift - 1074)
}
const down = (x: number) => Math.max(0, x - Math.abs(x) * (4 * eps) - Number.MIN_VALUE)
function lowerDifference(a: number, b: number) {
  const d = a - b
  if (d <= 0) return 0
  // Error-free TwoDiff recovers the rounding residual. Keep representable distances exact,
  // including when the requested clearance uses all the space left inside the byte band.
  const bv = a - d, av = d + bv
  return (a - av) + (bv - b) < 0 ? down(d) : d
}
function lineGap(a: Point, b: Point, x: number, y: number, side: number) {
  const dx = b[0] - a[0], dy = b[1] - a[1]
  const u = dx * (y - a[1]), v = dy * (x - a[0]), d = side * (u - v), error = errDet(u, v)
  if (d < -error) return 0
  if (d > error) return down((d - error) / (Math.abs(dx) + Math.abs(dy)))
  const numerator = BigInt(side) * exactCross(a, b, x, y)
  if (numerator <= 0n) return 0
  const abs = (z: bigint) => z < 0n ? -z : z
  return lowerRatio(numerator, abs(dyadic(b[0]) - dyadic(a[0])) + abs(dyadic(b[1]) - dyadic(a[1])))
}

/** Strict containment of every closed box in a simple triangulated disk. The reported
 * clearance is a downward-rounded L-infinity distance, hence also a Euclidean lower bound. */
export function verifyExactBoxUnionCoverage(vertices: readonly Point[], triangles: readonly Tri[], boxes: readonly ClosedBox[]) {
  const boundary = meshBoundary(vertices, triangles)
  const miss = (i: number) => ({covered: false, minClearanceUv: 0, firstMissedBoxIndex: i})
  if (!boundary) return miss(-1)
  const p = boundary.map(i => vertices[i])
  let clearance = Infinity
  for (let j = 0; j < boxes.length; j++) {
    const box = boxes[j]
    if (!validBox(box)) return miss(j)
    let inside = false
    for (let i = 0; i < p.length; i++) {
      const a = p[i], b = p[(i + 1) % p.length], right = b[0] > a[0], up = b[1] > a[1]
      if ((a[1] > box.y0) !== (b[1] > box.y0) &&
          orientation(a, b, box.x0, box.y0) === (up ? 1 : -1)) inside = !inside
      // Segment vs rectangle SAT: both box axes and the segment normal are exhaustive.
      // Sliding every box side out by r closes each gap at the normal's L1 rate.
      let gap = Math.max(lowerDifference(box.x0, Math.max(a[0], b[0])), lowerDifference(Math.min(a[0], b[0]), box.x1),
        lowerDifference(box.y0, Math.max(a[1], b[1])), lowerDifference(Math.min(a[1], b[1]), box.y1))
      if (gap < clearance) {
        if (a[0] !== b[0] && a[1] !== b[1]) gap = Math.max(gap,
          lineGap(a, b, up ? box.x1 : box.x0, right ? box.y0 : box.y1, 1),
          lineGap(a, b, up ? box.x0 : box.x1, right ? box.y1 : box.y0, -1))
        if (!(gap > 0)) return miss(j)
        clearance = Math.min(clearance, gap)
      }
    }
    // A connected rectangle disjoint from the entire boundary lies in one component.
    if (!inside) return miss(j)
  }
  return {covered: true, minClearanceUv: clearance, firstMissedBoxIndex: -1}
}

// True rectangle union area, including disjoint spans and overlapping certificate leaves.
function unionArea(boxes: readonly ClosedBox[]) {
  const xs = [...new Set(boxes.flatMap(b => [b.x0, b.x1]))].sort((a, b) => a - b)
  if (xs.length < 2) return 0
  const index = new Map(xs.map((x, i) => [x, i]))
  const events: {y: number; l: number; r: number; delta: number}[] = []
  for (const b of boxes) {
    if (b.y0 === b.y1 || b.x0 === b.x1) continue
    const l = index.get(b.x0)!, r = index.get(b.x1)!
    events.push({y: b.y0, l, r, delta: 1}, {y: b.y1, l, r, delta: -1})
  }
  events.sort((a, b) => a.y - b.y)
  const counts = new Int32Array(4 * xs.length), lengths = new Float64Array(counts.length)
  function update(i: number, a: number, b: number, l: number, r: number, delta: number) {
    if (l <= a && b <= r) counts[i] += delta
    else {
      const m = (a + b) >> 1
      if (l < m) update(2 * i, a, m, l, r, delta)
      if (m < r) update(2 * i + 1, m, b, l, r, delta)
    }
    lengths[i] = counts[i] ? xs[b] - xs[a] : b - a === 1 ? 0 : lengths[2 * i] + lengths[2 * i + 1]
  }
  let total = 0, last = events[0]?.y ?? 0
  for (const {y, l, r, delta} of events) {
    total += (y - last) * lengths[1]
    update(1, 0, xs.length - 1, l, r, delta)
    last = y
  }
  return total
}

// One strip per byte height for the graph, four for polishing. Only the original boxes certify a row.
function profile(boxes: readonly ClosedBox[], pad: number) {
  const blank = () => ({x0: Infinity, x1: -Infinity, y0: Infinity, y1: -Infinity})
  const rows: ClosedBox[] = Array.from({length: 255}, blank)
  const fine = Array.from({length: 255 * 4}, blank)
  let left = Infinity, bottom = Infinity, right = -Infinity, top = -Infinity
  for (const b of boxes) {
    const x0 = toByte(b.x0) - pad, x1 = toByte(b.x1) + pad
    const y0 = toByte(b.y0) - pad, y1 = toByte(b.y1) + pad
    left = Math.min(left, x0); right = Math.max(right, x1)
    bottom = Math.min(bottom, y0); top = Math.max(top, y1)
    for (let i = Math.max(0, Math.floor(y0 * 4)); i <= Math.min(fine.length - 1, Math.floor(y1 * 4)); i++) {
      const s = fine[i]
      s.x0 = Math.min(s.x0, x0); s.x1 = Math.max(s.x1, x1)
      s.y0 = Math.min(s.y0, Math.max(i / 4, y0)); s.y1 = Math.max(s.y1, Math.min((i + 1) / 4, y1))
    }
  }
  for (let i = 0; i < fine.length; i++) {
    const r = rows[i >> 2], s = fine[i]
    r.x0 = Math.min(r.x0, s.x0); r.x1 = Math.max(r.x1, s.x1)
    r.y0 = Math.min(r.y0, s.y0); r.y1 = Math.max(r.y1, s.y1)
  }
  const strips = fine.filter(r => r.x0 <= r.x1)
  const components: Point[] = []
  for (let i = 0; i < strips.length; i++) {
    const a = strips[i - 1], b = strips[i]
    if (!a || a.y1 < b.y0 || a.x1 < b.x0 || b.x1 < a.x0) components.push([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2])
  }
  return {rows, fine, strips, components, left, bottom, right, top, width: right - left, height: top - bottom,
    bounds: new Map<number, number>(), edges: new Map<number, boolean>()}
}
type Profile = ReturnType<typeof profile>
function inside(p: Point[], x: number, y: number) {
  let hit = false
  for (let i = 0; i < p.length; i++) {
    const a = p[i], b = p[(i + 1) % p.length]
    if ((a[1] > y) !== (b[1] > y) && (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) > x - a[0]) hit = !hit
  }
  return hit
}
function clearEdge(env: Profile, a: Point, b: Point) {
  const key = id(a) * 65536 + id(b)
  const known = env.edges.get(key)
  if (known !== undefined) return known
  const clear = checkEdge(env, a, b)
  env.edges.set(key, clear)
  return clear
}
function checkEdge(env: Profile, a: Point, b: Point) {
  const minY = Math.min(a[1], b[1]), maxY = Math.max(a[1], b[1])
  if (maxY <= env.bottom || minY >= env.top) return true
  const dx = b[0] - a[0], dy = b[1] - a[1]
  const minX = Math.min(a[0], b[0]), maxX = Math.max(a[0], b[0])
  for (let i = Math.max(0, minY * 4 - 1); i <= Math.min(env.fine.length - 1, maxY * 4); i++) {
    const r = env.fine[i]
    if (minX >= r.x1 || maxX <= r.x0 || minY > r.y1 || maxY < r.y0) continue
    if (!dy) return false
    const atLo = a[0] + dx * ((Math.max(minY, r.y0) - a[1]) / dy)
    const atHi = a[0] + dx * ((Math.min(maxY, r.y1) - a[1]) / dy)
    if (Math.max(atLo, atHi) > r.x0 && Math.min(atLo, atHi) < r.x1) return false
  }
  return true
}

type Probe = [number, number, number, number]
const id = (p: Point) => p[0] * 256 + p[1]
function poseProbe(witnesses: readonly FitWitness[]) {
  const buckets: Probe[][] = Array.from({length: 256}, () => [])
  const bin = (x: number) => clamp(Math.floor(x / 16), 0, 15)
  for (const {x, y} of witnesses) {
    const qx = toByte(x), qy = toByte(y)
    if (qx >= 0 && qx <= 255 && qy >= 0 && qy <= 255) buckets[16 * bin(qy) + bin(qx)].push([qx, qy, x, y])
  }
  const cache = new Map<number, boolean>()
  return (a: Point, b: Point, c: Point) => {
    if (!witnesses.length) return true
    const ia = id(a), ib = id(b), ic = id(c), lo = Math.min(ia, ib, ic), hi = Math.max(ia, ib, ic)
    const key = (lo * 65536 + (ia + ib + ic - lo - hi)) * 65536 + hi
    const old = cache.get(key)
    if (old !== undefined) return old
    const strict = (u: Point, v: Point, w: Probe) => {
      const d = (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
      // Bound includes re-encoding the UV witness and decoding the byte endpoints.
      if (Math.abs(d) > 1e-8) return d > 0
      return orientation([fromByte(u[0]), fromByte(u[1])], [fromByte(v[0]), fromByte(v[1])], w[2], w[3]) > 0
    }
    const test = (i: number) => buckets[i].some(w => strict(a, b, w) && strict(b, c, w) && strict(c, a, w))
    const center = 16 * bin((a[1] + b[1] + c[1]) / 3) + bin((a[0] + b[0] + c[0]) / 3)
    let hit = test(center)
    const x0 = bin(Math.min(a[0], b[0], c[0])), x1 = bin(Math.max(a[0], b[0], c[0]))
    const y0 = bin(Math.min(a[1], b[1], c[1])), y1 = bin(Math.max(a[1], b[1], c[1]))
    for (let y = y0; !hit && y <= y1; y++) for (let x = x0; !hit && x <= x1; x++) {
      const i = 16 * y + x
      if (i !== center) hit = test(i)
    }
    cache.set(key, hit)
    return hit
  }
}

function hitProbe(witnesses: readonly FitWitness[], poses: readonly (readonly FitWitness[])[] = []) {
  const probes = [witnesses, ...poses].map(poseProbe)
  return (a: Point, b: Point, c: Point) => probes.every(test => test(a,b,c))
}

// The smallest angle is opposite the shortest side, hence has the largest dot product.
// In byte space the cross products and dot products are exact small integers.
function angleTan(a: Point, b: Point, c: Point) {
  const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1]
  const dot = ux * vx + uy * vy
  return (ux * vy - uy * vx) / Math.max(dot, ux * ux + uy * uy - dot, vx * vx + vy * vy - dot)
}
type Candidate = {p: Point[]; triangles: Tri[]; area: number; empty: number}
function triangulator(floor: number, hit: ReturnType<typeof hitProbe>) {
  const score = new Float64Array(64), empty = new Uint8Array(64), split = new Int8Array(64)
  return (p: Point[], cost: number): Candidate | null => {
    const n = p.length
    empty.fill(99)
    for (let i = 0; i < n - 1; i++) { empty[i * 8 + i + 1] = 0; score[i * 8 + i + 1] = Infinity }
    for (let d = 2; d < n; d++) for (let i = 0; i + d < n; i++) {
      const j = i + d, pos = i * 8 + j
      for (let k = i + 1; k < j; k++) {
        const l = i * 8 + k, r = k * 8 + j
        let misses = empty[l] + empty[r]
        if (misses >= 99 || misses > empty[pos]) continue
        const quality = Math.min(angleTan(p[i], p[k], p[j]), score[l], score[r])
        if (!(quality >= floor) || (misses === empty[pos] && quality <= score[pos])) continue
        if (!hit(p[i], p[k], p[j])) misses++
        if (misses > empty[pos] || (misses === empty[pos] && quality <= score[pos])) continue
        empty[pos] = misses; score[pos] = quality; split[pos] = k
      }
    }
    if (empty[n - 1] === 99) return null
    const triangles: Tri[] = []
    function collect(i: number, j: number) {
      if (j === i + 1) return
      const k = split[i * 8 + j]
      triangles.push([i, k, j])
      collect(i, k); collect(k, j)
    }
    collect(0, n - 1)
    return {p, area: cost, triangles, empty: empty[n - 1]}
  }
}

type Offer = (p: Point[]) => Candidate | null
type Cap = {bottom: number; top: number; bx?: number; tx?: number}
type Chain = {p: Point[]; cost: number}
// With the knot height fixed, each strip bounds its X by a linear inequality.
function sideBound(env: Profile, v: Point, y: number, side: number) {
  const key = (id(v) * 256 + y) * 2 + Number(side > 0)
  const known = env.bounds.get(key)
  if (known !== undefined) return known
  const ay = v[1], ax = side * v[0], dy = Math.abs(y - ay)
  let slope = -Infinity
  for (let i = 4 * Math.min(ay, y); i < 4 * Math.max(ay, y); i++) {
    const s = env.fine[i]
    if (s.x0 > s.x1) continue
    const delta = (side > 0 ? s.x1 : -s.x0) - ax
    const near = y > ay ? s.y0 - ay : ay - s.y1
    const far = y > ay ? s.y1 - ay : ay - s.y0
    const distance = delta > 0 ? near : far
    if (distance > 0) slope = Math.max(slope, delta / distance)
    else if (delta > 0) {
      slope = Infinity
      break
    }
  }
  const bound = ax + slope * dy
  env.bounds.set(key, bound)
  return bound
}

// Each side has a foot, a concave neck, a branch extremum and a flat-cap endpoint.
// Construct supporting segments from both ends. Two independently chosen neck heights
// allow a leaning trunk. A common cap endpoint gives the five-triangle variant.
function trunkCrownSeeds(env: Profile, bottom: number, top: number, offer: Offer) {
  const tip = env.strips.at(-1)!
  for (const tx of [undefined,Math.round((tip.x0+tip.x1)/2)]) {
    const sides = [-1,1].map(side => {
      const byCount: Chain[][] = Array.from({length:7},()=>[])
      shoulderChains(env,{bottom,top,tx},side,byCount,true)
      const unique: Chain[]=[]
      for (const path of byCount[4].sort((a,b)=>a.cost-b.cost)) {
        const [foot,neck,crown]=path.p
        if (side*cross(foot,neck,crown)>=0 || unique.some(q=>q.p.every(([x,y],i)=>
          Math.abs(x-path.p[i][0])+Math.abs(y-path.p[i][1])<=5))) continue
        unique.push(path)
        if (unique.length===32) break
      }
      return unique
    })
    for (const l of sides[0]) for (const r of sides[1])
      offer([...r.p,...l.p.slice(0,tx===undefined ? 4 : 3).reverse()])
  }
}

function shoulderChains(env: Profile, cap: Cap, side: number, chains: Chain[][], flat: boolean) {
  const outer = (s: ClosedBox) => side > 0 ? s.x1 : -s.x0
  const stem = env.strips.filter(s => s.y1 <= env.bottom + 0.18 * env.height)
  if (!stem.length || cap.bx !== undefined || (!flat && cap.tx === undefined)) return
  const base = Math.max(...stem.map(outer)), spread = Math.max(...env.strips.map(outer)) - base
  if (spread < env.width * 0.12) return
  const shoulder = env.strips.find(s => outer(s) > base + spread * 0.18)!.y0
  const highest = side > 0 ? 255 : 0
  const add = (knots: number[], topX: number, stemX?: number) => {
    const ys = [cap.bottom, ...knots.map(Math.round), cap.top]
    if (ys.some((y, i) => i && y <= ys[i - 1])) return
    const n = ys.length, p = ys.map((y): Point => [highest, y])
    p[n - 1][0] = topX
    if (stemX !== undefined && n === 4) {
      // Fix the stem foot and cap, then take the tightest two supporting shoulder segments.
      p[0][0] = stemX
      const elbow = Math.ceil(sideBound(env, p[0], ys[1], side))
      if (!Number.isFinite(elbow) || side * elbow < 0 || side * elbow > 255) return
      p[1][0] = side * elbow
      const outside = Math.ceil(Math.max(sideBound(env, p[1], ys[2], side), sideBound(env, p[3], ys[2], side)))
      if (!Number.isFinite(outside) || side * outside < 0 || side * outside > 255) return
      p[2][0] = side * outside
    } else {
      // Work inward from the apex. A segment tangent at the armpit often requires a
      // vertex well beyond the widest point of that horizontal slice.
      for (let i = n - 2; i >= 0; i--) {
        const lower = i ? sideBound(env, p[i - 1], ys[i], side) : -Infinity
        const upper = sideBound(env, p[i + 1], ys[i], side)
        const x = side * Math.ceil(Math.max(upper, lower) - 1e-10)
        if (!Number.isFinite(x) || x < 0 || x > 255) return
        p[i][0] = x
      }
    }
    let cost = 0
    for (let i = 1; i < n; i++) cost += side * (p[i][0] + p[i - 1][0]) * (ys[i] - ys[i - 1]) / 2
    chains[n].push({p, cost})
  }
  const h = env.height, y = env.bottom
  const crown = env.strips.filter(s => s.y1 >= env.top - h * 0.06)
  const crest = Math.max(...crown.map(outer))
  const topXs = cap.tx !== undefined ? [cap.tx] : [0, 0.08, 0.16].map(t =>
    clamp(side * Math.ceil(crest + env.width * t), 0, 255))
  if (flat && cap.tx === undefined) {
    for (const dx of [0, 2, 5]) {
      const foot = side * Math.ceil(base + dx)
      for (const shift of [-0.08,-0.035,0,0.035]) for (const end of [0.40,0.51,0.64,0.76])
        for (const topX of topXs) add([shoulder + h*shift, y + h*end], topX, foot)
    }
  }
  for (const topX of topXs) for (const delta of [-0.08,-0.04,-0.015,0.015]) {
    const inner = shoulder + delta * h
    for (const end of [0.42,0.52,0.62,0.72,0.80]) {
      add([inner,y+h*end], topX)
      for (const middle of [inner+0.045*h,inner+0.09*h,inner+0.17*h]) add([inner,middle,y+h*end], topX)
    }
  }
}
function sideChains(env: Profile, cap: Cap, side: number, species: AdaptiveFitOptions['speciesHint']) {
  const outer = (s: ClosedBox) => side > 0 ? s.x1 : -s.x0
  const closest = (y: number) => {
    let i = clamp(Math.floor(y), 0, 254)
    if (env.rows[i].x0 <= env.rows[i].x1) return outer(env.rows[i])
    for (let d = 1; d < 255; d++) for (const j of [i - d, i + d]) {
      if (j >= 0 && j < 255 && env.rows[j].x0 <= env.rows[j].x1) return outer(env.rows[j])
    }
    return 0
  }
  const ys = new Set<number>([cap.bottom, cap.top])
  const addY = (y: number) => {
    const q = Math.round(y)
    if (q > cap.bottom && q < cap.top) ys.add(q)
  }
  for (const t of [0.12, 0.25, 0.4, 0.55, 0.7, 0.85]) addY(env.bottom + t * env.height)
  // Independent extrema on each side permit two different lower-crown / trunk shoulders.
  const bends: {y: number; strength: number}[] = []
  const reach = Math.max(2, Math.round(env.height / 14))
  for (let y = Math.ceil(env.bottom) + 1; y < env.top - 1; y++) {
    const strength = Math.abs(closest(y - reach) - 2 * closest(y) + closest(y + reach))
    bends.push({y, strength})
  }
  const selected: number[] = []
  for (const {y} of bends.sort((a, b) => b.strength - a.strength)) {
    if (selected.some(v => Math.abs(v - y) <= reach)) continue
    selected.push(y)
    addY(y); addY(y - 1); addY(y + 1)
    if (selected.length >= (species === 'broadleaf' ? 4 : 3)) break
  }
  type Path = {v: Point; prev?: Path; cost: number}
  const graph = [...ys].sort((a, b) => a - b).map(y => {
    const bx = y === cap.bottom ? cap.bx : y === cap.top ? cap.tx : undefined
    const at = Math.max(closest(y - 0.00001), closest(y))
    const offsets = species === 'broadleaf' && (y === cap.top || y < env.bottom + env.height/3)
      ? [0,1,0.015,0.03,0.05,0.075,0.12,0.18,0.28,0.48] : [0,1,0.03,0.075,0.15,0.28,0.48]
    const xs = bx === undefined ? [...new Set(offsets.map((d, i) =>
      clamp(side * Math.ceil(at + (i < 2 ? d : d * env.width)), 0, 255)))] : [bx]
    return xs.map(x => ({v: [x, y] as Point, paths: Array.from({length: 7}, (): Path[] => [])}))
  })
  for (const node of graph[0]) node.paths[1].push({v: node.v, cost: 0})
  for (let i = 0; i + 1 < graph.length; i++) for (const a of graph[i]) {
    const ay = a.v[1], ax = a.v[0] * side
    let row = ay, slope = -Infinity
    for (let j = i + 1; j < graph.length; j++) {
      const by = graph[j][0].v[1], dy = by - ay
      // Since every knot has integral height, each strip is visited once per start vertex.
      for (; row < by; row++) {
        const s = env.rows[row]
        if (s.x0 > s.x1) continue
        const delta = outer(s) - ax, height = (delta > 0 ? s.y0 : s.y1) - ay
        if (height > 0) slope = Math.max(slope, delta / height)
        else if (delta > 0) slope = Infinity
      }
      const bound = ax + slope * dy
      for (const b of graph[j]) {
        const bx = side * b.v[0]
        if (bx < bound - 1e-10) continue
        const weight = (ax + bx) * dy * 0.5
        for (let n = 1; n < 6; n++) for (const path of a.paths[n]) {
          const cost = path.cost + weight, bucket = b.paths[n + 1]
          if (bucket.length === 3 && cost >= bucket[2].cost) break
          let k = bucket.length
          while (k && cost < bucket[k - 1].cost) k--
          bucket.splice(k, 0, {v: b.v, prev: path, cost})
          if (bucket.length > 3) bucket.pop()
        }
      }
    }
  }
  const chains: Chain[][] = Array.from({length: 7}, () => [])
  for (let n = 2; n <= 6; n++) {
    const paths = graph[graph.length - 1].flatMap(v => v.paths[n]).sort((a, b) => a.cost - b.cost)
    for (const end of paths) {
      const p: Point[] = []
      for (let path: Path | undefined = end; path; path = path.prev) p.push(path.v)
      chains[n].push({p: p.reverse(), cost: end.cost})
    }
  }
  if (species !== 'conifer') shoulderChains(env, cap, side, chains, species === 'broadleaf')
  for (const paths of chains) paths.sort((a, b) => a.cost - b.cost)
  return chains
}

function chainSeeds(env: Profile, species: AdaptiveFitOptions['speciesHint'], offer: Offer) {
  const bottom = Math.max(0, Math.floor(env.bottom)), top = Math.min(255, Math.ceil(env.top))
  const mid = (s: ClosedBox) => Math.round((s.x0 + s.x1) / 2)
  const bx = mid(env.strips[0]), tx = mid(env.strips[env.strips.length - 1])
  const tip = Math.max(1, Math.ceil(env.height * (species === 'conifer' ? 0.022 : 0.04)))
  const high = Math.min(255, top + tip), low = Math.max(0, bottom - tip)
  const caps: Cap[] = [{bottom, top}, {bottom, top: high, tx}, {bottom: low, bx, top}, {bottom: low, bx, top: high, tx}]
  for (const cap of caps) {
    const left = sideChains(env, cap, -1, species), right = sideChains(env, cap, 1, species)
    const b = Number(cap.bx !== undefined), t = Number(cap.tx !== undefined)
    for (let n = 5; n <= 8; n++) {
      type Pair = {l: Chain; rs: Chain[]; i: number; cost: number}
      const heap: Pair[] = []
      function push(v: Pair) {
        let i = heap.length
        heap.push(v)
        while (i) {
          const parent = (i - 1) >> 1
          if (v.cost >= heap[parent].cost) break
          heap[i] = heap[parent]; i = parent
        }
        heap[i] = v
      }
      function pop() {
        const first = heap[0], last = heap.pop()!
        if (heap.length) {
          let i = 0
          while (2 * i + 1 < heap.length) {
            let j = 2 * i + 1
            if (j + 1 < heap.length && heap[j + 1].cost < heap[j].cost) j++
            if (last.cost <= heap[j].cost) break
            heap[i] = heap[j]; i = j
          }
          heap[i] = last
        }
        return first
      }
      // The sorted right lists are streams. Merge their heads without constructing the product.
      for (let nl = 2; nl <= 6; nl++) {
        const rs = right[n + b + t - nl]
        if (rs?.length) for (const l of left[nl]) push({l, rs, i: 0, cost: l.cost + rs[0].cost})
      }
      const allocations = new Map<number, number>()
      for (let tries = 0; heap.length && tries < 180;) {
        const {l, rs, i} = pop(), r = rs[i]
        if ((allocations.get(r.p.length) ?? 0) >= (species === 'broadleaf' ? 6 : 1)) continue
        const p = [...r.p, ...l.p.slice(b, l.p.length - t).reverse()]
        const candidate = offer(p)
        if (candidate && !candidate.empty) allocations.set(r.p.length, 1 + (allocations.get(r.p.length) ?? 0))
        if (i + 1 < rs.length) push({l, rs, i: i + 1, cost: l.cost + rs[i + 1].cost})
        tries++
      }
    }
  }
}

// Circumscribe the support in multiple orientations. Removing the least expensive
// supporting line gives independent tight crown, tilted canopy and conical tip seeds.
function crownSeeds(env: Profile, offer: Offer, species: AdaptiveFitOptions['speciesHint']) {
  type Line = {x: number; y: number; h: number}
  function supporting(x: number, y: number): Line {
    let h = -Infinity
    for (const b of env.strips) h = Math.max(h, x * (x > 0 ? b.x1 : b.x0) + y * (y > 0 ? b.y1 : b.y0))
    // Independent coordinate rounding can move any edge inward by at most this support.
    return {x, y, h: h + 0.501 * (Math.abs(x) + Math.abs(y))}
  }
  function meet(a: Line, b: Line): Point {
    const det = a.x * b.y - a.y * b.x
    if (det < 1e-7) return [Infinity, Infinity]
    return [(a.h * b.y - b.h * a.y) / det, (a.x * b.h - b.x * a.h) / det]
  }
  const offsets = [0, 0.5]
  if (species === 'windswept') {
    // Orient one set of canopy supporting lines along the measured lean between lower
    // and upper crown sections. A wind-swept cap may be oblique even at its widest point.
    const section = (f: number) => env.strips[Math.round(f * (env.strips.length - 1))]
    const a = section(0.35), b = section(0.85)
    offsets.push(40 * Math.atan2(b.x0 + b.x1 - a.x0 - a.x1, b.y0 + b.y1 - a.y0 - a.y1) / (2 * Math.PI))
  }
  for (const offset of offsets) {
    const lines: Line[] = []
    for (let i = 0; i < 40; i++) {
      const angle = 2 * Math.PI * (i + offset) / 40, x = Math.cos(angle), y = Math.sin(angle)
      lines.push(supporting(x, y))
    }
    while (lines.length >= 5) {
      const n = lines.length, v = lines.map((a, i) => meet(lines[(i + n - 1) % n], a))
      if (n <= 8) offer(v.map(([x, y]) => [Math.round(x), Math.round(y)]))
      let remove = -1, least = Infinity
      for (let i = 0; i < n; i++) {
        const next = (i + 1) % n, corner = meet(lines[(i + n - 1) % n], lines[next])
        const extra = Math.abs(cross(v[i], corner, v[next]))
        if (extra < least) { least = extra; remove = i }
      }
      if (remove < 0) break
      lines.splice(remove, 1)
    }
  }
  // Equiangular tangents in ellipse coordinates give compact overhead crowns at every count.
  for (let n = 5; n <= 8; n++) for (let phase = 0; phase < 8; phase++) {
    const lines = Array.from({length: n}, (_, i) => {
      const theta = 2 * Math.PI * (i + phase / 8) / n
      return supporting(Math.cos(theta), Math.sin(theta) * env.width / env.height)
    })
    offer(lines.map((line, i) => {
      const [x,y] = meet(lines[(i+n-1) % n], line)
      return [Math.round(x),Math.round(y)]
    }))
  }
}

// Find minimum-area monotone sides on the byte lattice. For two heights the
// side constraint is a lower bound on the outer endpoint. Once a path is
// feasible it stays feasible farther outward, so one prefix minimum covers
// every endpoint instead of testing every pair of horizontal coordinates.
function flatStemSeeds(env: Profile, offer: Offer) {
  const bottom = Math.floor(env.bottom), top = Math.ceil(env.top)
  const heights = new Set([bottom, top])
  for (let k = 1; k < 18; k++) heights.add(Math.round(bottom + k*(top-bottom)/18))
  const levels = [...heights].sort((a,b) => a-b)
  const maxNodes = levels.length * 256, counts = 6
  const sidePaths = (side: number) => {
    const outer = (s: ClosedBox) => side === 1 ? s.x1 : 255-s.x0
    const cost = Array.from({length:counts+1}, () => new Float64Array(maxNodes).fill(Infinity))
    const back = Array.from({length:counts+1}, () => new Int32Array(maxNodes).fill(-1))
    const lower = levels.map(y => {
      const touch = env.strips.filter(s => s.y0 <= y && s.y1 >= y)
      return Math.max(0, Math.ceil(touch.length ? Math.max(...touch.map(outer)) : outer(y === bottom ? env.strips[0] : env.strips.at(-1)!)))
    })
    for (let x = lower[0]; x <= 255; x++) cost[1][x] = 0
    for (let i = 0; i+1 < levels.length; i++) {
      const y = levels[i], offset = 256*i
      const slopes = new Float64Array(256).fill(-Infinity)
      let strip = y
      for (let j = i+1; j < levels.length; j++) {
        const z = levels[j], dy = z-y
        for (; strip < z; strip++) {
          const s = env.rows[strip]
          if (s.x0 > s.x1) continue
          const bound = outer(s)
          for (let x = lower[i]; x <= 255; x++) {
            const delta = bound-x, d = (delta > 0 ? s.y0 : s.y1)-y
            if (d > 0) slopes[x] = Math.max(slopes[x], delta/d)
            else if (delta > 0) slopes[x] = Infinity
          }
        }
        const thresholds = new Int16Array(256).fill(256)
        for (let x = lower[i]; x <= 255; x++)
          thresholds[x] = Math.min(256, Math.max(lower[j], Math.ceil(x + slopes[x]*dy - 1e-10)))
        for (let n = 1; n < counts; n++) {
          if (n > i+1 || (n === 1 && i > 0)) continue
          const bins = new Float64Array(256).fill(Infinity), origins = new Int32Array(256)
          for (let x = lower[i]; x <= 255; x++) {
            const threshold = thresholds[x], value = cost[n][offset+x] + x*dy/2
            if (threshold < 256 && value < bins[threshold]) { bins[threshold]=value; origins[threshold]=offset+x }
          }
          let best = Infinity, at = -1
          for (let x = lower[j]; x <= 255; x++) {
            if (bins[x] < best) { best=bins[x]; at=origins[x] }
            const value=best+x*dy/2, dst=j*256+x
            if (value < cost[n+1][dst]) { cost[n+1][dst]=value; back[n+1][dst]=at }
          }
        }
      }
    }
    const result: Chain[][] = Array.from({length:counts+1}, () => [])
    for (let n=2; n<=counts; n++) for (let x=lower.at(-1)!; x<=255; x++) {
      let at = (levels.length-1)*256+x
      if (!Number.isFinite(cost[n][at])) continue
      const price=cost[n][at], p: Point[]=[]
      for (let k=n; k>0; k--) {
        const q=at%256
        p.push([side===1 ? q : 255-q, levels[at>>8]])
        at=back[k][at]
      }
      result[n].push({p:p.reverse(),cost:price})
    }
    return result
  }
  const left=sidePaths(-1), right=sidePaths(1)
  for (let n=5; n<=8; n++) for (let k=2; k<=n-2; k++) {
    const ls = left[k], rs = right[n-k].slice().sort((a,b) => a.cost - b.cost)
    if (!rs.length) continue
    // Merge the cost-ordered streams without materializing every pair. Scanning
    // left sides in input order preserves the previous stable sort on cost ties.
    const cursor = new Uint16Array(ls.length), heads = Float64Array.from(ls, l => l.cost + rs[0].cost)
    let accepted = 0
    for (let tries = 0; tries < 384; tries++) {
      let at = -1, best = Infinity
      for (let j = 0; j < heads.length; j++) if (heads[j] < best) {
        at = j
        best = heads[j]
      }
      if (at < 0) break
      const l = ls[at], r = rs[cursor[at]++]
      heads[at] = l.cost + (rs[cursor[at]]?.cost ?? Infinity)
      const fit=offer([...r.p,...l.p.slice().reverse()])
      if (fit && !fit.empty && ++accepted===6) break
    }
  }
}

function enclosureSeeds(env: Profile, offer: Offer) {
  const extent = (lo: number, hi: number, length: number): [number, number] => {
    length = Math.min(255, Math.max(Math.ceil(hi) - Math.floor(lo), Math.ceil(length)))
    const start = clamp(Math.floor((lo + hi - length) / 2 + 0.5), 0, 255 - length)
    return [start, start + length]
  }
  const w = Math.max(4, Math.ceil(env.width), Math.ceil(env.height / 2))
  const h = Math.max(4, Math.ceil(env.height), Math.ceil(env.width / 2))
  const [l, r] = extent(env.left, env.right, w), [b, t] = extent(env.bottom, env.top, h)
  const x = Math.round((l + r) / 2), y = Math.round((b + t) / 2)
  const px = Math.max(2, Math.round((t - b) * 0.35)), py = Math.max(2, Math.round((r - l) * 0.35))
  for (const p of [
    [[l,b],[r,b],[r,t],[x,t+py],[l,t]],
    [[l,b],[x,b-py],[r,b],[r,t],[l,t]],
    [[l,b],[r,b],[r+px,y],[r,t],[l,t]],
    [[l,b],[r,b],[r,t],[l,t],[l-px,y]],
    [[l,b],[x,b],[r,b],[r,t],[x,t],[l,t]],
    [[l,b],[r,b],[r,y],[r,t],[l,t],[l,y]],
  ]) offer(p as Point[])
  const size = Math.max(w, h), [xl, xr] = extent(env.left, env.right, size), [yb, yt] = extent(env.bottom, env.top, size)
  const mx = Math.round((xr + xl) / 2), my = Math.round((yt + yb) / 2)
  offer([[xl,yb],[mx,yb],[xr,yb],[xr,my],[xr,yt],[mx,yt],[xl,yt],[xl,my]])
}

function polish(seed: Candidate, env: Profile, solve: ReturnType<typeof triangulator>, coupled: boolean, objective?: (p: Point[], area: number) => number) {
  let best = seed
  const n = seed.p.length
  function moves(i: number, j: number, proposals: {a: Point; b: Point; cost: number}[]) {
    const p = best.p.slice(), prev = p[(i + n - 1) % n], next = p[(j + 1) % n]
    const limit = objective ? objective(best.p, best.area) : best.area
    const scored = []
    for (const proposal of proposals) {
      p[i] = proposal.a; p[j] = proposal.b
      const score = objective ? objective(p, proposal.cost) : proposal.cost
      if (score < limit) scored.push({ ...proposal, score })
    }
    scored.sort((u,v) => u.score - v.score)
    for (const {a, b, cost} of scored) {
      if (!clearEdge(env, prev, a) || !clearEdge(env, b, next) || (i !== j && !clearEdge(env, a, b))) continue
      p[i] = a; p[j] = b
      if (n === 5 && p.some((v, k) => cross(p[(k + n - 1) % n], v, p[(k + 1) % n]) === 0)) continue
      if (!simple(p, cross) || !env.components.every(([x, y]) => inside(p, x, y))) continue
      const fit = solve(p, cost)
      if (fit && fit.empty <= best.empty) { best = fit; break }
    }
  }
  const byte = ([x, y]: Point) => x >= 0 && x <= 255 && y >= 0 && y <= 255
  for (let sweep = 0; sweep < 3; sweep++) {
    const before = best.area
    for (let k = 0; k < n; k++) {
      const i = sweep % 2 ? n - k - 1 : k
      const p = best.p, a = p[i], prev = p[(i + n - 1) % n], next = p[(i + 1) % n]
      const proposals = []
      for (const offset of [0,-1,1,-2,2,-4,4,-7,7,-12,12,-20,20,-32,32]) {
        const y = a[1] + offset
        if (y < 0 || y > 255) continue
        let lo = 0, hi = 255
        for (const [v, direction] of [[prev, 1], [next, -1]] as const) {
          if (y === v[1]) continue
          const side = Math.sign(y - v[1]) * direction, bound = Math.ceil(sideBound(env, v, y, side) - 1e-10)
          if (side > 0) lo = Math.max(lo, bound)
          else hi = Math.min(hi, -bound)
        }
        if (lo > hi) continue
        const chooseLo = next[1] > prev[1]
        for (const inset of [0,1,3,6,12,24,Math.abs(a[0] - (chooseLo ? lo : hi))]) {
          const x = chooseLo ? Math.min(lo + inset, hi) : Math.max(hi - inset, lo)
          const cost = best.area + ((x - a[0]) * (next[1] - prev[1]) + offset * (prev[0] - next[0])) / 2
          if (cost > 0 && (objective || cost < best.area)) {
            const q: Point = [x, y]
            proposals.push({a: q, b: q, cost})
          }
        }
      }
      moves(i, i, proposals)
    }
    if (best.area === before) break
  }
  for (const step of [6, 3, 1]) {
    for (let i = 0; i < n; i++) {
      const p = best.p, a = p[i], prev = p[(i + n - 1) % n], next = p[(i + 1) % n]
      const proposals = []
      for (const dx of [-2, -1, 0, 1, 2]) for (const dy of [-2, -1, 0, 1, 2]) {
        const q: Point = [a[0] + dx * step, a[1] + dy * step]
        const cost = best.area + step * (dx * (next[1] - prev[1]) + dy * (prev[0] - next[0])) / 2
        if ((objective || cost < best.area) && cost > 0 && byte(q)) proposals.push({a: q, b: q, cost})
      }
      moves(i, i, proposals)
    }
    if (!coupled) continue
    // Slide both ends of a shoulder/canopy edge along the adjacent edges at once.
    // Neither endpoint alone necessarily has a feasible improving move.
    for (let i = 0; i < n; i++) {
      const p = best.p, j = (i + 1) % n, a = p[i], b = p[j], prev = p[(i + n - 1) % n], next = p[(j + 1) % n]
      const along = (v: Point, from: Point, step: number): Point => {
        const dx = v[0] - from[0], dy = v[1] - from[1], length = Math.hypot(dx, dy)
        return [v[0] + Math.round(step * dx / length), v[1] + Math.round(step * dy / length)]
      }
      const proposals = []
      for (const s of [-2, -1, 0, 1, 2]) for (const t of [-2, -1, 0, 1, 2]) {
        const u = along(a, prev, s * step), v = along(b, next, t * step)
        const cost = best.area + (cross(prev, u, v) + cross(prev, v, next) - cross(prev, a, b) - cross(prev, b, next)) / 2
        if (cost > 0 && (objective || cost < best.area) && byte(u) && byte(v)) proposals.push({a: u, b: v, cost})
      }
      moves(i, j, proposals)
    }
  }
  if (objective) {
    // Sweep both ends of a side together. Moving one end alone can cross the certified
    // shoulder even when the new edge is tangent and has less empty area.
    for (const step of [6, 3, 1]) for (let i = 0; i < n; i++) {
      const j = (i+1) % n, p = best.p, a = p[i], b = p[j]
      const prev = p[(i+n-1) % n], next = p[(j+1) % n]
      const proposals = []
      for (const dy of [-step,0,step]) for (const dx of [-step,0,step]) {
        const u: Point = [a[0]+dx, a[1]+dy]
        if (!byte(u) || !clearEdge(env,prev,u)) continue
        for (const delta of [-2*step,-step,0,step,2*step]) {
          const y = b[1]+delta
          if (y < 0 || y > 255) continue
          let lo = 0, hi = 255
          for (const [v, direction] of [[u,1],[next,-1]] as const) {
            const side = Math.sign(y-v[1])*direction
            if (!side) continue
            const bound = Math.ceil(sideBound(env,v,y,side)-1e-10)
            if (side > 0) lo = Math.max(lo,bound)
            else hi = Math.min(hi,-bound)
          }
          if (lo > hi) continue
          for (const x of [lo, hi, clamp(b[0],lo,hi)]) {
            const v: Point = [x,y]
            const cost = best.area + (cross(prev,u,v)+cross(prev,v,next)-cross(prev,a,b)-cross(prev,b,next))/2
            proposals.push({a:u,b:v,cost})
          }
        }
      }
      moves(i,j,proposals)
    }
  }
  return best
}

function invalidRow(supportArea: number): AdaptiveFitResult {
  const bytes = new Uint8Array(20)
  bytes.fill(255, 16)
  return {bytes, triCount: 3, vertexCount: 5, vertices: [], boundary: [], triangles: [], nominalArea: 0,
    minAngleDeg: 0, supportArea, fitterExcessArea: 0, minClearanceUv: 0, emptyTriangleCount: 0, valid: false}
}

// Spend the next vertex where the smaller mesh actually wastes area. A bevel
// tightens a rounded crown; a reflex vertex can follow a trunk under a branch.
function splitSeed(seed: Candidate, env: Profile, offer: Offer) {
  const p = seed.p, n = p.length
  for (let i = 0; i < n; i++) {
    const prev = p[(i+n-1)%n], a = p[i], b = p[(i+1)%n]
    const point = (a: Point, b: Point, t: number): Point =>
      [Math.round(a[0]+t*(b[0]-a[0])), Math.round(a[1]+t*(b[1]-a[1]))]
    for (const t of [0.2,0.4,0.65,0.85]) for (const u of [0.2,0.4,0.65,0.85]) {
      offer([...p.slice(0,i),point(a,prev,t),point(a,b,u),...p.slice(i+1)])
    }
    const dx = b[0]-a[0], dy = b[1]-a[1], length = Math.hypot(dx,dy)
    if (length < 8) continue
    for (const t of [0.2,0.35,0.5,0.65,0.8]) {
      const mid = point(a,b,t)
      let low = 0, high = Math.ceil(length/2)
      while (high-low > 1) {
        const d = (low+high)>>1
        const v: Point = [Math.round(mid[0]-d*dy/length),Math.round(mid[1]+d*dx/length)]
        if (v.some(q => q<0 || q>255) || !clearEdge(env,a,v) || !clearEdge(env,v,b)) high=d
        else low=d
      }
      if (low > 0) {
        const v: Point = [Math.round(mid[0]-low*dy/length),Math.round(mid[1]+low*dx/length)]
        offer([...p.slice(0,i+1),v,...p.slice(i+1)])
      }
    }
  }
}

export function fitTangram(boxes: readonly ClosedBox[], witnesses: readonly FitWitness[], opts: AdaptiveFitOptions = {}): AdaptiveFitResult {
  const degrees = Math.max(18, opts.minAngleDeg ?? 18), margin = opts.clearanceUv ?? 1e-5
  const tolerance = opts.smallerTriTolerance ?? 0.005
  if (!Number.isFinite(degrees) || degrees > 60 || !Number.isFinite(margin) || margin < 0 ||
      !Number.isFinite(tolerance) || tolerance < 0) throw new RangeError('Invalid Tangram fit options')
  if (!boxes.length || !boxes.every(validBox)) return invalidRow(0)
  const supportArea = unionArea(boxes)
  if (boxes.some(b => {
    const room = Math.min(b.x0 + 0.25, b.y0 + 0.25, 1.25 - b.x1, 1.25 - b.y1)
    return room <= 0 || margin > room
  })) return invalidRow(supportArea)
  const env = profile(boxes, margin * scale + 1e-10)
  const foot = env.strips.filter(s => s.y0 < env.bottom + env.height * 0.25)
  const hasStem = opts.speciesHint !== 'conifer' && opts.uprightCard !== false && foot.length > 0 &&
    Math.max(...foot.map(s=>s.x1)) - Math.min(...foot.map(s=>s.x0)) < 0.45 * env.width
  const hit = hitProbe(witnesses, opts.witnessPoses), triangulate = triangulator(Math.tan(degrees * Math.PI / 180), hit)
  const cap = opts.uprightCard !== undefined
  // Neither 0 nor 1 is on the byte lattice. If the certificate reaches the
  // card edge, the next outward byte is required for positive clearance.
  const bottom = Math.floor(env.bottom), roof = Math.ceil(env.top)
  const bounded = (p: Point[]) => !cap || p.every(v => v[1] >= bottom && v[1] <= roof)
  const solve = (p: Point[], cost: number) => bounded(p) ? triangulate(p,cost) : null
  const seeds: Candidate[][] = Array.from({length: 9}, () => []), enclosures: Candidate[] = []
  // Charge an overshooting canopy tip in proportion to the tree width, in byte-grid area units.
  // Prefix sums integrate the extra width beside thin parts of the silhouette in O(vertices).
  const thin = new Float64Array(256), moment = new Float64Array(256)
  for (const [y, s] of env.rows.entries()) {
    const weight = s.x1 >= s.x0 && s.x1 - s.x0 < 0.36 * env.width ? 1 : 0
    thin[y+1] = thin[y] + weight
    moment[y+1] = moment[y] + weight * (y+0.5)
  }
  function objective(p: Point[], cost: number) {
    if (!hasStem) return cost
    let narrowArea = 0, top = 0
    for (let i = 0; i < p.length; i++) {
      const [x,y] = p[i], [u,v] = p[(i+1) % p.length]
      top = Math.max(top, y)
      if (v === y) continue
      const length = thin[v] - thin[y]
      narrowArea += x * length + (u-x) / (v-y) * (moment[v] - moment[y] - length*y)
    }
    return cost + 0.12 * narrowArea + 1.5 * env.width * Math.max(0, top - Math.ceil(env.top))
  }
  const score = (c: Candidate) => objective(c.p, c.area)
  const rank = (a: Candidate, b: Candidate) => a.empty - b.empty || score(a) - score(b)
  function offer(p: Point[]): Candidate | null {
    if (!bounded(p)) p=p.map(([x,y])=>[x,clamp(y,bottom,roof)])
    const n = p.length, cost = area(p), pool = seeds[n], last = pool[2]
    if (cost <= 0 || (last?.empty === 0 && score(last) <= cost)) return null
    if (p.some(([x, y]) => !Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x > 255 || y > 255)) return null
    if (n === 5 && p.some((v, i) => cross(p[(i + n - 1) % n], v, p[(i + 1) % n]) === 0)) return null
    if (!simple(p, cross) || !p.every((a, i) => clearEdge(env, a, p[(i + 1) % n])) ||
        !env.components.every(([x, y]) => inside(p, x, y))) return null
    const fit = solve(p, cost)
    if (fit) {
      const similar = pool.findIndex(c => c.p.some((_, shift) => p.every(([x,y], i) => {
        const v = c.p[(i + shift) % n]
        return Math.abs(x - v[0]) + Math.abs(y - v[1]) <= 7
      })))
      if (similar < 0 || rank(fit, pool[similar]) < 0) {
        if (similar >= 0) pool.splice(similar, 1)
        pool.push(fit); pool.sort(rank)
        if (pool.length > 3) pool.pop()
      }
    }
    return fit
  }
  enclosureSeeds(env, p => {
    const fit = offer(p)
    if (fit) enclosures.push(fit)
    return fit
  })
  const waistSeeds: Candidate[] = []
  if (hasStem) {
    trunkCrownSeeds(env,bottom,roof,p => {
      const n=p.length, cost=area(p)
      if (waistSeeds.length>=12 && objective(p,cost)>=score(waistSeeds.at(-1)!)) return null
      const ti=[0,1,n-2,n-1], ci=Array.from({length:n-2},(_,i)=>i+1)
      const trunk=ti.map(i=>p[i]), crown=ci.map(i=>p[i])
      if (trunk.some((v,i)=>cross(v,trunk[(i+1)%4],trunk[(i+2)%4])<=0)) return null
      const a=solve(trunk,area(trunk)), b=solve(crown,area(crown))
      if (!a || !b || a.empty || b.empty || !simple(p,cross) ||
        !p.every((v,i)=>clearEdge(env,v,p[(i+1)%n])) || !env.components.every(([x,y])=>inside(p,x,y))) return null
      const triangles=[...a.triangles.map(t=>t.map(i=>ti[i]) as Tri),...b.triangles.map(t=>t.map(i=>ci[i]) as Tri)]
      const seed={p,triangles,area:cost,empty:0}
      waistSeeds.push(seed)
      waistSeeds.sort(rank)
      if (waistSeeds.length>12) waistSeeds.pop()
      return seed
    })
    flatStemSeeds(env, offer)
  }
  crownSeeds(env, offer, opts.speciesHint)
  chainSeeds(env, opts.speciesHint, offer)
  // The byte grid is square. Sideways sweeps find tilted crown edges and
  // independently sloped trunk shoulders missed by the horizontal strips.
  const turned = opts.speciesHint === 'broadleaf'
    ? profile(boxes.map(b => ({x0:1-b.y1,x1:1-b.y0,y0:b.x0,y1:b.x1})), margin*scale+1e-10) : undefined
  const rotate = (w: FitWitness) => ({x:1-w.y,y:w.x})
  const turnSolve = turned && triangulator(Math.tan(degrees*Math.PI/180),hitProbe(witnesses.map(rotate),opts.witnessPoses?.map(p=>p.map(rotate))))
  if (turned) {
    chainSeeds(turned,opts.speciesHint,p => offer(p.map(([x,y])=>[y,255-x])))
  }
  const candidates: Candidate[] = [...enclosures]
  if (opts.incumbent) {
    const mesh=decodeAdaptiveMesh(opts.incumbent)
    const p=mesh.boundary.map(i=>mesh.vertices[i].map(v=>Math.round(toByte(v))) as Point)
    const seed=offer(p)
    if (seed) candidates.push(seed)
    // The tight cap can cut a pointed corner into a short horizontal edge.
    // Keep both intersections, then try omitting each remaining corner in turn.
    let clipped=p
    for (const [y,side] of [[bottom,1],[roof,-1]]) {
      const points: Point[]=[]
      for (let i=0;i<clipped.length;i++) {
        const a=clipped[i], b=clipped[(i+1)%clipped.length]
        if ((a[1]-y)*side>=0) points.push(a)
        if ((a[1]-y)*(b[1]-y)<0) {
          const x=a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])
          points.push([b[1]>a[1]?Math.ceil(x):Math.floor(x),y])
        }
      }
      clipped=points
    }
    if (clipped.length>=5 && clipped.length<=9) for (const shape of clipped.length<=8?[clipped]:
      clipped.map((_,i)=>clipped.filter((_,j)=>i!==j))) {
      const c=offer(shape)
      if (c) candidates.push(c)
    }
  }
  for (const pool of seeds) {
    const tightened = pool.map(seed => polish(seed, env, solve, seed.area / scale ** 2 - supportArea > tolerance))
    candidates.push(...pool, ...tightened)
    let lead = tightened.sort(rank)[0]
    if (lead && turned && turnSolve) {
      const side = polish({...lead,p:lead.p.map(([x,y])=>[255-y,x])},turned,turnSolve,true)
      const fit = solve(side.p.map(([x,y])=>[y,255-x]),side.area)
      if (fit && rank(fit,lead)<0) { candidates.push(fit); lead=fit }
    }
    if (lead && lead.p.length < 8) splitSeed(lead, env, offer)
    if (lead && lead.area / scale ** 2 - supportArea > tolerance) candidates.push(polish(lead, env, solve, true))
  }
  {
    // Intersect a pointed candidate with the certified top. If the bevel needs a ninth
    // vertex, try removing one corner. Every proposal still goes through the same proof.
    const top = roof
    for (const seed of candidates.slice()) {
      if (seed.p.every(v => v[1] <= top)) continue
      const capped: Point[] = []
      for (let i = 0; i < seed.p.length; i++) {
        const a = seed.p[i], b = seed.p[(i + 1) % seed.p.length]
        if (a[1] <= top) capped.push(a)
        if ((a[1] < top && b[1] > top) || (a[1] > top && b[1] < top)) {
          const x = a[0] + (b[0] - a[0]) * (top - a[1]) / (b[1] - a[1])
          capped.push([b[1] > a[1] ? Math.ceil(x) : Math.floor(x), top])
        }
      }
      const proposals = capped.length <= 8 ? [capped] : capped.map((_, i) => capped.filter((_, j) => i !== j))
      for (const p of proposals) if (p.length >= 5 && p.length <= 8) {
        const fit = offer(p)
        if (fit) candidates.push(fit)
      }
    }
  }
  if (hasStem) {
    for (let n = 5; n <= 8; n++) {
      const pool = candidates.filter(c => !c.empty && c.p.length === n).sort(rank)
      const roof = Math.ceil(env.top)
      const capped = pool.filter(c => c.p.every(v => v[1] <= roof)).slice(0, 3)
      if (pool[0]) candidates.push(polish(pool[0], env, solve, true, objective))
      const capObjective = (p: Point[], cost: number) => p.some(v => v[1] > roof) ? Infinity : objective(p,cost)
      for (const seed of capped) candidates.push(polish(seed, env, solve, true, capObjective))
    }
  }
  const waists = (p: Point[]) => p.filter((v,i) =>
    v[1] < env.bottom+0.53*env.height && cross(p[(i+p.length-1)%p.length],v,p[(i+1)%p.length]) < 0)
  const bilateral = (p: Point[]) => {
    const necks = waists(p)
    return necks.length === 2 && Math.abs(necks[0][0]-necks[1][0]) > 2
  }
  if (waistSeeds.length) {
    const neckObjective = (p: Point[], cost: number) => bounded(p) && bilateral(p) ? objective(p,cost) : Infinity
    const best = waistSeeds.sort(rank).slice(0,4)
    for (const seed of best) candidates.push(seed,polish(seed,env,solve,true,neckObjective))
  }
  // The proposal envelope has a numerical pad; it can protrude past the byte band even
  // when the original box has exactly the required clearance. Certify these directly.
  const band: Point[][] = [
    [[0,0],[128,0],[255,0],[255,255],[128,255],[0,255]],
    [[0,0],[128,0],[255,0],[255,128],[255,255],[128,255],[0,255],[0,128]],
  ]
  for (const p of band) {
    const fit = solve(p, area(p))
    if (fit) candidates.push(fit)
  }
  function tryRemovingEmptyEars() {
    // Sparse poses can leave necessary support outside all opaque witnesses. Before
    // retaining an empty ear, try removing it from the actual mesh and re-certify.
    const seen = new Set<string>()
    for (const c of candidates) {
      if (!c.empty || c.p.length <= 5) continue
      const uses = Array<number>(c.p.length).fill(0)
      for (const tri of c.triangles) for (const i of tri) uses[i]++
      for (const [a,b,d] of c.triangles) {
        const tip = [a,b,d].find(i => uses[i] === 1)
        if (tip === undefined || hit(c.p[a], c.p[b], c.p[d])) continue
        const p = c.p.filter((_, i) => i !== tip), key = p.map(id).join(',')
        if (seen.has(key)) continue
        seen.add(key)
        const fit = solve(p, area(p))
        if (!fit) continue
        const uv = p.map(([x,y]): Point => [fromByte(x),fromByte(y)])
        const proof = verifyExactBoxUnionCoverage(uv, fit.triangles, boxes)
        if (proof.covered && proof.minClearanceUv >= margin) candidates.push(fit)
      }
    }
  }
  // Select within a fixed tolerance of the absolute best area (avoid cascading allowances).
  // Serialize before verification: the certificate belongs to exactly the bytes the baker stores.
  let triedRemoval = false
  while (candidates.length) {
    const empty = Math.min(...candidates.map(c => c.empty))
    if (empty && !triedRemoval) {
      tryRemovingEmptyEars()
      triedRemoval = true
      continue
    }
    const batch = candidates.filter(c => c.empty === empty)
    const limit = Math.min(...batch.map(c=>c.area)) + tolerance * scale ** 2
    const chosen = batch.filter(c => c.area <= limit).sort((a,b) => a.p.length-b.p.length || a.area-b.area)[0]
    const uv = chosen.p.map(([x, y]): Point => [fromByte(x), fromByte(y)])
    const bytes = encodeAdaptiveMesh(uv, chosen.triangles), mesh = decodeAdaptiveMesh(bytes)
    const proof = verifyExactBoxUnionCoverage(mesh.vertices, mesh.triangles, boxes)
    const minAngleDeg = Math.min(...mesh.triangles.map(([a, b, c]) =>
      Math.atan(angleTan(mesh.vertices[a], mesh.vertices[b], mesh.vertices[c])) * 180 / Math.PI))
    if (proof.covered && proof.minClearanceUv >= margin && minAngleDeg >= degrees) {
      const nominalArea = area(mesh.boundary.map(i => mesh.vertices[i]))
      return {...mesh, bytes, valid: true, minAngleDeg, nominalArea, supportArea,
        fitterExcessArea: nominalArea - supportArea, minClearanceUv: proof.minClearanceUv, emptyTriangleCount: empty}
    }
    candidates.splice(candidates.indexOf(chosen), 1)
  }
  return invalidRow(supportArea)
}
