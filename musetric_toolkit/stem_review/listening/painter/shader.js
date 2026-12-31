export const BANDS = 3;
export const VIEW_BYTES = 48 + BANDS * 32;

const levels = (side) => Array.from({ length: BANDS }, (_, band) => `@group(0) @binding(${2 + side * BANDS + band}) var<storage, read> level${side}${band}: array<f32>;`).join('\n');

const pick = (side) => Array.from({ length: BANDS }, (_, band) => `    case ${side * BANDS + band}u: { return level${side}${band}[at]; }`).join('\n');

export const SHADER = `
struct View {
  size: vec2f,
  pitch: vec2f,
  steps: u32,
  columns: u32,
  sides: u32,
  padding: u32,
  slots: vec2u,
  display: vec2f,
  bins: array<vec4f, ${BANDS}>,
  shares: array<vec4f, ${BANDS}>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> palette: array<vec4f, 256>;
${levels(0)}
${levels(1)}

@vertex
fn corner(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn level(band: u32, at: u32) -> f32 {
  switch band {
${pick(0)}
${pick(1)}
    default: { return 0.0; }
  }
}

fn share(band: u32, hz: f32) -> f32 {
  let edges = view.shares[band];
  let rise = select(clamp((hz - edges.x) / max(edges.y - edges.x, 1.0), 0.0, 1.0), 1.0, hz >= edges.y);
  let fall = select(clamp((edges.w - hz) / max(edges.w - edges.z, 1.0), 0.0, 1.0), 1.0, hz <= edges.z);
  return min(rise, fall);
}

fn between(side: u32, band: u32, slot: u32, low: f32, high: f32) -> f32 {
  let count = view.bins[band].x;
  let start = slot * u32(count);
  let named = side * ${BANDS}u + band;
  let first = ceil(low / view.bins[band].y);
  let last = min(count - 1.0, ceil(high / view.bins[band].y) - 1.0);
  if (last >= first) {
    var sum = 0.0;
    for (var bin = u32(first); bin <= u32(last); bin += 1u) {
      sum += level(named, start + bin);
    }
    return sum / (last - first + 1.0);
  }
  let middle = min(count - 1.001, 0.5 * (low + high) / view.bins[band].y);
  let lower = u32(middle);
  return mix(level(named, start + lower), level(named, start + lower + 1u), fract(middle));
}

@fragment
fn colour(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let height = view.pitch.y - view.pitch.x;
  let row = floor(position.y);
  let high = exp2(view.pitch.y - height * row / view.size.y);
  let low = exp2(view.pitch.y - height * (row + 1.0) / view.size.y);
  let first = u32(position.x) * view.steps;
  var power = 0.0;
  for (var step = 0u; step < view.steps; step += 1u) {
    var sum = 0.0;
    for (var band = 0u; band < ${BANDS}u; band += 1u) {
      let weight = share(band, sqrt(low * high)) * view.bins[band].z;
      if (weight <= 0.0) {
        continue;
      }
      for (var side = 0u; side < view.sides; side += 1u) {
        let slot = (view.slots[side] + first + step) % view.columns;
        sum += weight * between(side, band, slot, low, high);
      }
    }
    power = max(power, sum);
  }
  let shown = (10.0 * log2(max(power, 1e-20)) / log2(10.0) - view.display.x) * 255.0 / (view.display.y - view.display.x);
  return palette[u32(clamp(shown, 0.0, 255.0))];
}
`;
