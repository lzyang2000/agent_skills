# Running MuJoCo physics and an ONNX policy in the browser

A procedure for taking a trained control policy and its MuJoCo model and making
them run entirely client-side — no server, no per-visitor compute, deployable as
a static upload.

Written to be followed start to finish. It is framework- and project-agnostic;
substitute your own paths and term names where marked. Assumes you have a working
MJCF, a policy exported to ONNX, and *some* code that already runs that policy
against that model (a deploy node, an eval script — anything).

---

## Read this first

Two facts shape everything below.

**One: the physics and the network are the easy part.** Loading MuJoCo in WASM and
evaluating an MLP are each an afternoon. Reproducing the *observation contract* is
the whole job.

**Two: observation bugs are silent.** A wrong history layout, a transposed image, a
stale normalizer — none of these throw. They produce a correctly-shaped vector
with plausible statistics, and the robot stands there and falls over for no
visible reason. You cannot debug these by watching the demo. You catch them only
by diffing against a reference implementation, which is why Phase 2 exists and why
it comes before anything visual.

The corollary: **build in the order given.** Every phase has an exit criterion that
isolates one class of error. Skipping ahead means debugging several unknowns at
once, and the visual ones will mislead you about the numerical ones.

---

# Procedure

## Phase 0 — Establish the contract by reading code

Do not start from the training config. Start from whatever code was **validated
against the real system** (a deploy node, a sim2real bridge). The training config
mixes domain randomisation, privileged critic terms and sim-only signals in with
the real observation; the deploy path contains exactly what the checkpoint was
exported against.

Read that code and write down explicitly:

- the observation terms, **in order**, with their dimensions
- the history length, and whether the flatten is term-major or frame-major
- any frame-stack offsets, and whether they run newest-first or oldest-first
- what scaling, clipping or normalisation is applied, and where
- the action post-processing (scale, offset, clamp) and the control rate

Then read the training/asset code for what is **not in your MJCF**:

- actuator definitions and per-joint gains
- joint armature (reflected rotor inertia)
- solver settings: timestep, iterations, integrator, decimation
- collision filtering: condim, priority, per-geom friction
- **which XML file the trainer actually loaded** — see Reference B, this one bites

Where a value is derivable from a documented formula, derive it and assert the
relationship in your generator rather than copying a number. Where it is a frozen
constant in the deploy code, generate your JS constants *from that file* so they
cannot drift.

> **Exit criterion:** you can state the full observation layout and every physics
> parameter, and you know which file each came from.

## Phase 1 — Compile and step the model

Build the browser physics model (Reference A, B) and get it running headlessly in
Node before touching a browser.

```js
import load_mujoco from '@mujoco/mujoco';
const mj = await load_mujoco();
mj.FS.mkdirTree('/work');
mj.FS.writeFile('/work/scene.xml', xmlText);
const model = mj.MjModel.mj_loadXML('/work/scene.xml');
const data  = new mj.MjData(model);
for (let i = 0; i < 100; i++) mj.mj_step(model, data);
```

Resolve every index by name and cache it (Reference A). Assert your joint list
matches the policy's expected order.

> **Exit criterion:** `nq`, `nv`, `nu` match expectations; 100 steps run without
> NaN; a timing loop shows the step cost (expect well under 1 ms for ~30 DoF).

## Phase 2 — Reproduce the observation, and prove it

Port the observation assembly, then **prove it equals the reference implementation
element-wise.** This is the highest-value step in the whole process and it is
cheap.

If your reference is Python and dependency-light (numpy only — check, deploy code
often is), import it directly and emit reference vectors:

```python
# tools/xcheck_obs.py  — run: python3 tools/xcheck_obs.py > ref.json
import json, sys
import numpy as np
from your.deploy.module import ProprioHistory, FrameRing, assemble_obs, normalise

rng = np.random.default_rng(0)           # fixed seed: failures must reproduce
hist, ring = ProprioHistory(4), FrameRing(OFFSETS)
ticks = []
for _ in range(25):                      # enough ticks to fill every ring slot
    inputs = {name: rng.standard_normal(dim).astype(np.float32)
              for name, dim in TERMS}
    # Span the interesting cases, including out-of-range values that exercise
    # clamping and sentinel handling.
    raw = rng.uniform(-0.5, 6.0, FRAME_DIM).astype(np.float32)

    hist.append(**inputs)
    frame   = normalise(raw)
    stacked = ring.push(frame)
    obs     = assemble_obs(hist.vector(), stacked)
    ticks.append({"in":  {k: v.tolist() for k, v in inputs.items()}
                       | {"raw": raw.tolist()},
                  "out": {"frame": frame.tolist(), "stacked": stacked.tolist(),
                          "proprio": hist.vector().tolist(),
                          "obs": obs.reshape(-1).tolist()}})
json.dump({"offsets": list(OFFSETS), "ticks": ticks}, sys.stdout)
```

and diff them in JS:

```js
// tools/xcheck_obs.mjs — run: node tools/xcheck_obs.mjs ref.json
import { readFileSync } from 'node:fs';
import { ProprioHistory, FrameRing, assembleObs } from '../src/obs.js';
import { normalise } from '../src/sensor.js';

const ref  = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const hist = new ProprioHistory();
const ring = new FrameRing(ref.offsets, FRAME_DIM);
let worst = { err: 0 };

for (let t = 0; t < ref.ticks.length; t++) {
  const { in: inp, out } = ref.ticks[t];
  const frame   = normalise(Float32Array.from(inp.raw));
  const stacked = ring.push(frame);
  hist.append(TERM_ORDER.map((k) => Float32Array.from(inp[k])));
  const got = { frame, stacked, proprio: hist.vector(),
                obs: assembleObs(hist.vector(), stacked) };

  for (const key of Object.keys(out)) {
    if (got[key].length !== out[key].length) {
      throw new Error(`tick ${t} ${key}: ${got[key].length} != ${out[key].length}`);
    }
    for (let i = 0; i < out[key].length; i++) {
      const err = Math.abs(got[key][i] - out[key][i]);
      if (err > worst.err) worst = { err, key, t, i };
    }
  }
}
if (worst.err > 1e-6) {
  console.error(`FAIL ${worst.err.toExponential(3)} in ${worst.key} tick ${worst.t} idx ${worst.i}`);
  process.exit(1);
}
console.log(`PASS (max abs error ${worst.err.toExponential(3)})`);
```

Three details that make this work: run **enough ticks to fill every ring slot**
(more than your largest frame offset); feed **out-of-range raw values** so clamping
and sentinel handling are exercised rather than assumed; and compare **each
intermediate**, not just the final vector — knowing it is the *stack* rather than
the *history* that diverges saves an hour.

Expect agreement to ~1e-7 (float32 rounding). Anything larger is a real bug.

> **Exit criterion:** tens of thousands of values match to <1e-6. If your reference
> is not importable, dump vectors from it once by hand and diff those.

## Phase 3 — Stand

Run the policy in the headless harness with no disturbance and hold the
equilibrium it was trained to hold. Log base height and tilt.

This exercises the physics contract — gains, armature, integrator, decimation —
and proprioception at once. It is the first point where a wrong `kp`, a missing
armature, or a swapped joint order becomes visible.

> **Exit criterion:** stable for several seconds, base height and orientation
> within a few percent of nominal. **If this fails, stop.** Nothing downstream is
> meaningful and task metrics will be noise.

## Phase 4 — Do the task

Only now add the task (a disturbance, a goal, a thrown object) and measure
success. A plausible-but-wrong observation passes Phase 3 and fails here.

Compare against a **documented baseline** so the number means something — a
do-nothing controller's failure rate, or a published success rate for the same
checkpoint. "It seems to work" is not a result.

Two traps, both of which cost real hours:

**Reset per-episode detectors.** Any event detector holding state across episodes
will misread the reset itself as an event. A contact detector keyed on "sudden
velocity change" flags every teleport-to-start as a contact and reports ~100%
failure no matter how well the policy performs. Construct detectors *per episode*,
and comment why.

**Settle ambiguous conventions by measurement.** If you cannot determine a
convention from the code (image row order is the classic), implement both and
compare task performance. A 4–10× difference in outcome is decisive, and far
faster than reasoning about it. Confirm geometrically too (Reference D).

If the policy visibly under-reacts, go to Reference E before suspecting the
checkpoint.

> **Exit criterion:** performance in the same range as the reference
> implementation, and clearly better than the do-nothing baseline.

## Phase 5 — Render

Only after the numbers are right (Reference F). Rendering bugs are obvious;
numerical ones are not. Doing this last means anything that looks wrong now *is* a
rendering bug.

## Phase 6 — Ship

Payload, hosting and loop pacing: Reference G and H.

---

# Reference

## A. MuJoCo WASM essentials

```bash
npm install @mujoco/mujoco
```

`mj.FS` is the Emscripten virtual filesystem — write mesh/texture assets into it
before compiling if your XML references them. `data.qpos`, `qvel`, `ctrl`, `xpos`,
`xquat`, `sensordata` are live `Float64Array` views into WASM memory, readable
**and writable** (that is how you set a reset pose or teleport an object). After
writing state directly, call `mj_forward` to refresh derived quantities.

**Use the single-threaded build.** The multi-threaded one needs
`SharedArrayBuffer`, which requires `Cross-Origin-Opener-Policy` and
`Cross-Origin-Embedder-Policy` response headers. Static hosts cannot send those,
so it fails to start. Not a real cost — physics is sub-millisecond.

**Index maps, always by name:**

```js
const OBJ = mj.mjtObj;
const j = mj.mj_name2id(model, OBJ.mjOBJ_JOINT.value, name);   // -1 if absent
const qposAdr = model.jnt_qposadr[j];
const dofAdr  = model.jnt_dofadr[j];
const sensAdr = model.sensor_adr[mj.mj_name2id(model, OBJ.mjOBJ_SENSOR.value, s)];
```

Wrong joint order is the most likely silent failure. Resolve and assert at
startup.

**Bundlers:** the glue resolves its `.wasm` via
`new URL('mujoco.wasm', import.meta.url)`, which modern bundlers rewrite into a
hashed asset automatically. Do nothing. If you also copy the binary into your
static directory and pass a `locateFile` override, you ship it **twice** (~10 MB
each) — grep the build output for two copies.

## B. The model your trainer actually used

RL frameworks build the final model programmatically; the XML on disk is a
starting point. Commonly added at build time and therefore missing from it:

- **Actuators.** Many robot MJCFs have no `<actuator>` block at all. Reproduce the
  trainer's position actuators explicitly:
  ```xml
  <position joint="J" kp="..." kv="..." forcerange="-e e"/>
  ```
  giving `force = kp*(target - q) - kv*qdot`, clamped — the same PD real hardware
  runs. `implicitfast` integrates the `kv` term implicitly and is the stable
  choice at typical gains.
- **Joint armature.** Materially changes dynamics.
- **Solver settings** and the control decimation.
- **Collision filtering.**

**Check which file the trainer loaded.** If it loads `robot.xml` directly, then
defaults in a wrapping `scene.xml` — joint damping, friction loss, armature —
never reached the trained model, even though they sit right next to it and look
authoritative. Getting this backwards gives you damping the policy never trained
against. Grep for the actual load call.

**Derive, then assert.** If gains follow a formula (e.g. stiffness from a target
natural frequency `ω` and damping ratio `ζ`: `kp = I·ω²`, `kv = 2ζIω`), invert it
to recover `I` from the frozen `kp` and assert the `kv` relation holds:

```js
const ARMATURE = KP.map((kp) => kp / (OMEGA * OMEGA));
KD.forEach((kd, i) => {
  const expect = 2 * ZETA * ARMATURE[i] * OMEGA;
  if (Math.abs(kd - expect) > 1e-9 * Math.max(1, Math.abs(kd))) {
    throw new Error(`KD[${i}] is not 2ζIω — the gain formula changed`);
  }
});
```

Now a change to the training config fails loudly instead of drifting silently.

**Strip visual meshes from the physics model.** If every body has an explicit
`<inertial>` and collisions are primitives, the simulation never touches your
visual meshes — a robot's STL set is often tens of megabytes, the physics-only XML
tens of kilobytes. Strip the mesh assets and visual geoms, but **first record which
mesh hung on which body, with its local offset**, into a small manifest; that
mapping is exactly what you just deleted and the renderer needs it.

## C. Policy: runtime or extracted weights

### Option 1 — onnxruntime-web

```js
import * as ort from 'onnxruntime-web';
ort.env.wasm.numThreads = 1;                  // same COOP/COEP constraint
const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
const out = await session.run({ [session.inputNames[0]]: tensor });
```

Handles any graph, fast SIMD kernels. Costs **~13 MB** of runtime WASM.

### Option 2 — extract the weights

Most control policies are a small MLP. Check first:

```bash
strings model.onnx | grep -oE '^(Gemm|MatMul|Add|Elu|Relu|Tanh|Sub|Div|Sigmoid)$' | sort -u
```

A typical actor is `Sub → Div → (Gemm → Elu)×N → Gemm`: a fixed mean/std
normalizer plus an MLP. That is ~50 lines of JS, and dropping 13 MB for it is
worth doing.

Read the initializers at build time with a minimal protobuf reader — no dependency
needed. The fields:

```
ModelProto.graph       = 7 (message)     TensorProto.dims      = 1 (repeated int64, may be packed)
GraphProto.node        = 1 (repeated)    TensorProto.data_type = 2 (int32; 1 == FLOAT)
GraphProto.initializer = 5 (repeated)    TensorProto.name      = 8 (string)
NodeProto.op_type      = 4 (string)      TensorProto.raw_data  = 9 (bytes)
NodeProto.attribute    = 5 (repeated)    AttributeProto: name=1, f=2, i=3
```

Walk fields as `(key >> 3, key & 7)` and skip unknown ones by wire type (0=varint,
1=64-bit, 2=length-delimited, 5=32-bit). Emit one flat `Float32Array` blob plus a
JSON manifest of `{name, role, shape, offset, count}`.

Non-negotiables:

- **`Gemm` has `transB=1`** in PyTorch exports: weights are `[out, in]` and the
  layer computes `x @ Wᵀ + b`.
- **Read attributes; do not assume them** — `alpha`, `beta`, `transB`, the ELU
  `alpha`. Assert the op sequence *and* the dataflow (each node consuming the
  previous node's named output), so a re-export with different structure fails
  loudly instead of being silently mis-evaluated.
- **Find tensors structurally, not by name.** Locate the std tensor as *the `Div`
  node's second input*, not as `onnx::Div_24` — a re-export renumbers it.
- **Assert operand order**: `Sub` must be `obs − mean`, and `Div` must have the
  `Sub` output as numerator. A reversed export inverts your normalizer silently.
- **Allocate nothing per call.** You run at 50 Hz; preallocate the normalized input
  and every layer output at load.

```js
export function createMlp(manifest, buffer) {
  const f = new Float32Array(buffer);
  const view = (t) => f.subarray(t.offset, t.offset + t.count);
  const { mean, std, layers, eluAlpha } = unpack(manifest, view);
  const bufs = layers.map((l) => new Float32Array(l.out));
  const x = new Float32Array(manifest.inputDim);

  return { inputDim: manifest.inputDim, run(obs) {
    if (obs.length !== x.length) throw new Error(`obs ${obs.length} != ${x.length}`);
    for (let i = 0; i < x.length; i++) x[i] = (obs[i] - mean[i]) / std[i];
    let inp = x;
    for (let li = 0; li < layers.length; li++) {
      const { w, b, out, in: nin } = layers[li];
      const o = bufs[li];
      for (let r = 0; r < out; r++) {
        let acc = b[r];                    // float64 accumulation, rounded per node
        const row = r * nin;
        for (let c = 0; c < nin; c++) acc += w[row + c] * inp[c];
        o[r] = li < layers.length - 1
          ? (acc > 0 ? acc : eluAlpha * (Math.exp(acc) - 1))
          : acc;
      }
      inp = o;
    }
    return inp;
  }};
}
```

**Then prove it.** A few hundred random inputs at mixed scales through both your
implementation and ONNX Runtime, requiring max absolute difference < 1e-4. Exact
equality is unrealistic (float32 accumulation order); anything larger is a bug.
Expect hand-written scalar JS to be ~5–10× slower per inference than ORT's SIMD
GEMM — at 50 Hz with a ~600k-parameter MLP that is still ~2% of one core.

### Look for a normalizer inside the graph

If the export contains a `Sub`/`Div` pair against stored mean/std, normalization is
**already in the model** and you must feed **raw** observations. Normalizing again
in JS is silent and catastrophic — the policy still emits plausible actions.

## D. Observation conventions

**Term order and history layout.** Stacked-history observations are usually
*term-major*: `[term0 frame0..frameN, term1 frame0..frameN, ...]`, oldest to
newest within each term. Frame-major gives an identical length and identical
statistics that the policy cannot use, with no error.

**Frame-stack direction.** Confirm newest-first vs oldest-first, and whether offset
0 means the current step. With ring buffers, mind that JS `%` returns negative for
negative operands — use `((i % L) + L) % L`.

**First-frame fill.** Decide what the stack contains before it is full — zeros, or
the first frame replicated? Match the reference; a zero-padded stack looks like a
huge transient.

**Image conventions.** For any 2D sensor: is row 0 top or bottom? Which way does
the column index run? Derive from the camera frame — in MuJoCo, camera +x is
image-right, +y is image-up, looking down −z, so `fovy` is vertical and the
horizontal half-extent scales by aspect. Then **verify geometrically**: move a
known object and check the lit-pixel centroid travels the expected direction. A
descending object should walk the row centroid from low index to high if row 0 is
the top.

**Analytic sensors beat rendering.** If the observation is a masked sensor image
containing one known primitive, closed-form intersection is exact, trivial, and
skips the whole render-and-read-back path:

```js
// ray-sphere, returning true geometric distance along the ray
const oc = sub(rayOrigin, centre);
const b = dot(dir, oc), c = dot(oc, oc) - r * r, disc = b * b - c;
if (disc < 0) return MISS;
let t = -b - Math.sqrt(disc);
if (t < 0) t = -b + Math.sqrt(disc);        // origin inside the sphere
if (t < 0) return MISS;                     // sphere behind the origin
```

## E. Sensor fidelity — the one that looks like a bad policy

**Symptom:** the policy reacts, but late and weakly. It is not obviously broken.
You start suspecting the checkpoint.

**Cause:** at coarse sensor resolutions an object can be smaller than one cell. One
ray per cell centre misses it entirely until it is very close. Work out the range
at which your object first subtends a full cell:

```
cell_angle    ≈ fov / n_cells
detect_range  ≈ object_radius / tan(cell_angle / 2)
```

If that range is much shorter than the reaction window the policy needs, **you are
starving it of exactly the signal it was trained on.**

**Fix:** reproduce the deployed *sampling*, not just the deployed *resolution*. If
the real pipeline downsamples a high-resolution sensor by **min-pooling**, hardware
registers sub-cell objects that a point sample misses — so supersample within each
cell and min-pool:

```js
// s×s sub-rays per cell, min-pooled — mirrors a min-pool downsample on hardware
for (let i = 0; i < nCells; i++) {
  let best = Infinity;
  for (let k = 0; k < s * s; k++, o += 3) {
    const t = intersect(rays, o);
    if (t < best) best = t;
  }
  out[i] = best === Infinity ? FAR : normalise(best);
}
```

**Verify the fix by measuring first-detection range** before and after, not by
watching. 3×3 is usually enough; check whether 5×5 buys anything before paying for
it.

Also check whether training randomised the object's **size**. If it did and you
pinned the nominal value, you may be sitting at one end of the trained
distribution — which compounds this exact problem.

## F. Rendering

Let MuJoCo own the transforms; the renderer only draws them.

```js
group.position.set(data.xpos[3*b], data.xpos[3*b+1], data.xpos[3*b+2]);
group.quaternion.set(                  // MuJoCo (w,x,y,z) -> three (x,y,z,w)
  data.xquat[4*b+1], data.xquat[4*b+2], data.xquat[4*b+3], data.xquat[4*b]);
```

**MuJoCo is z-up, three.js is y-up.** Rotate one parent group by −90° about X and
put everything inside it, rather than converting per object. Then remember that
anything *outside* that group — camera targets, lights — still needs converting:
MuJoCo `(x, y, z)` draws at `(x, z, −y)`. Mixing these up gives a camera that
tracks in a mirrored direction, confusing precisely because it *almost* works.

**The metalness trap.** `MeshStandardMaterial` with `metalness > 0` and no
environment map renders nearly black — a metal surface shows what it reflects and
there is nothing to reflect. Adding lights does not fix it:

```js
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
pmrem.dispose();
```

Also lift very dark materials on a light backdrop; a 0.2-grey trim crushes to flat
black and loses panel edges.

**Mesh budget.** Robot STLs are far too heavy to ship raw. Vertex clustering —
quantize vertices to a grid, average each cell, drop collapsed triangles, dedupe —
is ~50 lines and typically reaches ~15% of the original triangle count with no
visible change at web resolution. Validate that per-mesh bounding boxes survive
within a few percent, so a collapsed mesh fails the build instead of shipping.

Falling back to drawing collision primitives when meshes fail to load turns a
broken asset into a degraded demo rather than an invisible robot.

## G. Static hosting

- **Single-threaded everything** — no COOP/COEP needed.
- **Self-contained**: vendor all assets. Grep the build output for unexpected
  external hosts, `localhost`, and absolute local paths.
- **Set the base path** for subdirectory deploys, and test *through that exact
  path* — base-path bugs appear only in the deployed layout. Serving a local
  directory tree that mirrors the real URL structure catches them.
- **Correct MIME types**: `.wasm` must be `application/wasm` for streaming
  compilation.
- **Lazy-load.** If embedded in a larger page, create the `<iframe>` on click so a
  visitor who never launches it downloads none of it.
- **Pause when off-screen.** Have the parent report visibility
  (`IntersectionObserver` → `postMessage`) and stop stepping; also handle
  `document.hidden`. Drop elapsed time rather than banking it, or resuming
  triggers a catch-up burst.
- Judge payload by **compressed** size: a 10 MB WASM is ~2.5 MB gzipped.

## H. Control loop pacing

Step physics on a fixed control clock accumulated against real time; render
independently.

```js
acc += dt;                        // OUTSIDE any in-flight guard — see below
if (!stepping) {
  stepping = true;
  let n = 0;
  while (acc >= CONTROL_DT && n++ < 3) { acc -= CONTROL_DT; await step(); }
  if (acc > 4 * CONTROL_DT) acc = 0;
  stepping = false;
}
```

If stepping is async, the browser can fire the next animation frame while a batch
is still awaiting. Accumulate elapsed time **unconditionally**, or those frames'
time is silently dropped and the simulation runs slow — a bug that looks like poor
performance rather than a logic error. Cap the catch-up so one stall cannot spiral
into a long synchronous burst.

---

# Diagnostics: symptom → cause

| Symptom | Look at |
| --- | --- |
| Collapses instantly, no control | Joint order; actuator gains; missing armature; wrong decimation |
| Stands, then falls with no disturbance | Integrator/timestep; `kv` damping; joint damping you added that training never had (B) |
| Stands fine, ignores the task | Observation layout (Phase 2); normalizer applied twice (C); sensor starvation (E) |
| Reacts late and weakly | Sensor sampling / object size (E) |
| Reacts in the wrong direction | Image column or row convention; z-up/y-up mixup in a camera or light (D, F) |
| Actions are large but nothing moves | Action scale/offset; target blending; `forcerange` clamping |
| ~100% task failure regardless of policy | An event detector holding state across episodes (Phase 4) |
| Robot renders black or invisible | `metalness` with no environment map; mesh load failure (F) |
| Works locally, breaks when deployed | Base path; MIME types; a duplicated or missing WASM (A, G) |
| Simulation runs in slow motion | Time accumulated inside an async guard (H) |

---

# Pitfall checklist

- [ ] Single-threaded WASM builds (physics **and** inference)
- [ ] Joint/body/sensor indices resolved by name and asserted at startup
- [ ] Actuators, armature, solver settings the trainer added programmatically
- [ ] Confirmed **which** XML the trainer actually loaded
- [ ] Gains derived from their formula, with the relation asserted
- [ ] Raw observations if the ONNX embeds a normalizer
- [ ] Term-major vs frame-major history verified against a reference
- [ ] Frame-stack direction, offset-0 meaning, and first-frame fill
- [ ] Image row/column conventions verified geometrically **and** by measurement
- [ ] Deployed sensor *sampling* reproduced, not just resolution
- [ ] Object size randomisation matched
- [ ] ONNX tensors located structurally; `transB`/`alpha` read, not assumed
- [ ] Quaternion order `(w,x,y,z)` → `(x,y,z,w)`; z-up → y-up, including lights
- [ ] `scene.environment` set if any material has metalness
- [ ] Per-episode detectors constructed per episode
- [ ] Nothing allocated per control step in the hot path
- [ ] One copy of each WASM binary in the build output
- [ ] Assets generated from in-repo sources so they cannot drift
