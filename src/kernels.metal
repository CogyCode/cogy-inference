#include <metal_stdlib>
using namespace metal;

constant uint BITS [[function_constant(0)]];
constant uint GROUP [[function_constant(1)]];
constant bool GATHER [[function_constant(2)]];
constant bool SPARSE [[function_constant(3)]];
constant bool PLAIN [[function_constant(4)]];
constant uint ROWS [[function_constant(5)]];
constant uint MOST_ROWS = 8;
constant bool GATED = !PLAIN;
constant float CENTER = PLAIN ? 0.0f : 1.0f;

constant uint LANES = 32;
constant uint ROUTED = 1024;
constant uint PICKED = 32;

static inline uint3 bytes3(device const uchar* at) { return uint3(at[0], at[1], at[2]); }

static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

constant uint SQUASH [[function_constant(6)]];
constant bool WHOLE [[function_constant(7)]];

static inline float finish(float x) {
    if (SQUASH == 0) return x;
    const float v = x / float(SQUASH);
    return v * sigmoid(v);
}

struct Eight { float4 a, b; };

static inline Eight unpack(device const uchar* at) {
    if (BITS == 8) {
        return Eight{float4(at[0], at[1], at[2], at[3]), float4(at[4], at[5], at[6], at[7])};
    }
    if (BITS == 4) {
        const uint4 v = uint4(at[0], at[1], at[2], at[3]);
        const uint4 low = v & 15, high = v >> 4;
        return Eight{float4(low.x, high.x, low.y, high.y), float4(low.z, high.z, low.w, high.w)};
    }
    if (BITS == 2) {
        const uint4 steps = uint4(0, 2, 4, 6);
        return Eight{float4((uint4(at[0]) >> steps) & 3), float4((uint4(at[1]) >> steps) & 3)};
    }
    if (BITS == 3) {
        const uint3 v = bytes3(at);
        const uint word = v.x | v.y << 8 | v.z << 16;
        return Eight{float4((uint4(word) >> uint4(0, 3, 6, 9)) & 7), float4((uint4(word) >> uint4(12, 15, 18, 21)) & 7)};
    }
    if (BITS == 6) {
        const uint3 v = bytes3(at), w = bytes3(at + 3);
        const uint4 steps = uint4(0, 6, 12, 18);
        return Eight{float4((uint4(v.x | v.y << 8 | v.z << 16) >> steps) & 63), float4((uint4(w.x | w.y << 8 | w.z << 16) >> steps) & 63)};
    }
    const uint low = at[0] | uint(at[1]) << 8 | uint(at[2]) << 16;
    const uint high = at[2] >> 4 | uint(at[3]) << 4 | uint(at[4]) << 12;
    const uint4 steps = uint4(0, 5, 10, 15);
    return Eight{float4((uint4(low) >> steps) & 31), float4((uint4(high) >> steps) & 31)};
}

struct Sixteen { float4 a, b, c, d; };

static inline Sixteen unpack_sixteen(device const uchar* at) {
    device const uint* w = (device const uint*)at;
    if (BITS == 8) {
        return Sixteen{float4(as_type<uchar4>(w[0])), float4(as_type<uchar4>(w[1])), float4(as_type<uchar4>(w[2])), float4(as_type<uchar4>(w[3]))};
    }
    if (BITS == 6) {
        const uint x = w[0], y = w[1], z = w[2];
        return Sixteen{float4((uint4(x) >> uint4(0, 6, 12, 18)) & 63), float4(uint4(x >> 24, x >> 30 | y << 2, y >> 4, y >> 10) & 63),
                       float4(uint4(y >> 16, y >> 22, y >> 28 | z << 4, z >> 2) & 63), float4((uint4(z) >> uint4(8, 14, 20, 26)) & 63)};
    }
    if (BITS == 4) {
        const ushort4 v = ushort4(as_type<uchar4>(w[0])), u = ushort4(as_type<uchar4>(w[1]));
        const ushort4 low = v & 15, high = v >> 4, last = u & 15, top = u >> 4;
        return Sixteen{float4(low.x, high.x, low.y, high.y), float4(low.z, high.z, low.w, high.w),
                       float4(last.x, top.x, last.y, top.y), float4(last.z, top.z, last.w, top.w)};
    }
    const Eight q = unpack(at), r = unpack(at + BITS);
    return Sixteen{q.a, q.b, r.a, r.b};
}

static inline float4 four(device const float* x) { return float4(x[0], x[1], x[2], x[3]); }

kernel void quantized_matmul(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    device const uint* experts [[buffer(5), function_constant(GATHER)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1], repeat = p[2];
    const uint out = group.x * simds + simd;
    if (out >= outputs) return;
    const uint row = group.y;
    size_t matrix_row = out;
    if (GATHER) matrix_row += size_t(experts[row]) * outputs;
    device const uchar* packed = (device const uchar*)(weight + matrix_row * (inputs * BITS / 32));
    device const bfloat* s = scales + matrix_row * (inputs / GROUP);
    device const bfloat* b = biases + matrix_row * (inputs / GROUP);
    device const float* in = x + size_t(row / repeat) * inputs;
    float total = 0;
    for (uint block = lane; block < inputs / 8; block += LANES) {
        const float4 low = four(in + block * 8), high = four(in + block * 8 + 4);
        const Eight q = unpack(packed + block * BITS);
        const uint g = block * 8 / GROUP;
        total += float(s[g]) * (dot(q.a, low) + dot(q.b, high)) + float(b[g]) * (dot(low, 1.0f) + dot(high, 1.0f));
    }
    y[size_t(row) * outputs + out] = finish(simd_sum(total));
}

constant uint OUTS = 4;

static inline Eight unpack_fast(device const uchar* at) {
    if (BITS == 4) {
        const ushort4 v = ushort4(as_type<uchar4>(*(device const uint*)at));
        const ushort4 low = v & 15, high = v >> 4;
        return Eight{float4(low.x, high.x, low.y, high.y), float4(low.z, high.z, low.w, high.w)};
    }
    if (BITS == 8) {
        device const uint* w = (device const uint*)at;
        return Eight{float4(as_type<uchar4>(w[0])), float4(as_type<uchar4>(w[1]))};
    }
    return unpack(at);
}

kernel void quantized_matmul_fours(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    device const uint* experts [[buffer(5), function_constant(GATHER)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1], repeat = p[2];
    const uint first = (group.x * simds + simd) * OUTS;
    if (first >= outputs) return;
    const uint row = group.y;
    size_t matrix_row = first;
    if (GATHER) matrix_row += size_t(experts[row]) * outputs;
    const uint stride = inputs * BITS / 8, groups = inputs / GROUP;
    device const uchar* packed = (device const uchar*)weight + matrix_row * stride;
    device const bfloat* s = scales + matrix_row * groups;
    device const bfloat* b = biases + matrix_row * groups;
    device const float4* in = (device const float4*)(x + size_t(row / repeat) * inputs);
    float4 total = 0;
    for (uint block = lane; block < inputs / 8; block += LANES) {
        const float4 low = in[block * 2], high = in[block * 2 + 1];
        const float plain = dot(low, 1.0f) + dot(high, 1.0f);
        const uint g = block * 8 / GROUP;
        for (uint o = 0; o < OUTS; ++o) {
            const Eight q = unpack_fast(packed + o * stride + block * BITS);
            total[o] += float(s[o * groups + g]) * (dot(q.a, low) + dot(q.b, high)) + float(b[o * groups + g]) * plain;
        }
    }
    total = simd_sum(total);
    if (lane < OUTS) y[size_t(row) * outputs + first + lane] = finish(total[lane]);
}

constant uint INPUT_PARTS = 4;

kernel void quantized_matmul_parts(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float4* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* partial [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint part = simd % INPUT_PARTS, out = group * (simds / INPUT_PARTS) + simd / INPUT_PARTS;
    float total = 0;
    if (out < outputs) {
        device const uchar* packed = (device const uchar*)(weight + size_t(out) * (inputs * BITS / 32));
        device const bfloat* s = scales + size_t(out) * (inputs / GROUP);
        device const bfloat* b = biases + size_t(out) * (inputs / GROUP);
        for (uint block = part * LANES + lane; block < inputs / 8; block += INPUT_PARTS * LANES) {
            const float4 low = x[block * 2], high = x[block * 2 + 1];
            const Eight q = unpack_fast(packed + block * BITS);
            const uint g = block * 8 / GROUP;
            total += float(s[g]) * (dot(q.a, low) + dot(q.b, high)) + float(b[g]) * (dot(low, 1.0f) + dot(high, 1.0f));
        }
    }
    total = simd_sum(total);
    if (lane == 0) partial[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0 || part != 0 || out >= outputs) return;
    for (uint i = 1; i < INPUT_PARTS; ++i) total += partial[simd + i];
    y[out] = finish(total);
}

kernel void expert_units(
    device const uint* gate_weight [[buffer(0)]],
    device const bfloat* gate_scales [[buffer(1)]],
    device const bfloat* gate_biases [[buffer(2)]],
    device const uint* up_weight [[buffer(3)]],
    device const bfloat* up_scales [[buffer(4)]],
    device const bfloat* up_biases [[buffer(5)]],
    device const float* x [[buffer(6)]],
    device const uint* experts [[buffer(7)]],
    device float* y [[buffer(8)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1], repeat = p[2];
    const uint first = (group.x * simds + simd) * OUTS;
    if (first >= outputs) return;
    const uint row = group.y;
    const size_t matrix_row = size_t(experts[row]) * outputs + first;
    const uint stride = inputs * BITS / 8, groups = inputs / GROUP;
    const size_t start = matrix_row * stride, set = matrix_row * groups;
    device const uchar* gates = (device const uchar*)gate_weight + start;
    device const uchar* ups = (device const uchar*)up_weight + start;
    device const float4* in = (device const float4*)(x + size_t(row / repeat) * inputs);
    float4 gate = 0, up = 0;
    for (uint block = lane; block < inputs / 8; block += LANES) {
        const float4 low = in[block * 2], high = in[block * 2 + 1];
        const float plain = dot(low, 1.0f) + dot(high, 1.0f);
        const uint g = block * 8 / GROUP;
        for (uint o = 0; o < OUTS; ++o) {
            const size_t at = set + o * groups + g;
            const Eight a = unpack_fast(gates + o * stride + block * BITS), b = unpack_fast(ups + o * stride + block * BITS);
            gate[o] += float(gate_scales[at]) * (dot(a.a, low) + dot(a.b, high)) + float(gate_biases[at]) * plain;
            up[o] += float(up_scales[at]) * (dot(b.a, low) + dot(b.b, high)) + float(up_biases[at]) * plain;
        }
    }
    gate = simd_sum(gate);
    up = simd_sum(up);
    if (lane < OUTS) y[size_t(row) * outputs + first + lane] = gate[lane] * sigmoid(gate[lane]) * up[lane];
}

kernel void quantized_matmul_rows(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint out = group.x * simds + simd;
    if (out >= outputs) return;
    const uint first = group.y * ROWS;
    device const uchar* packed = (device const uchar*)(weight + size_t(out) * (inputs * BITS / 32));
    device const bfloat* s = scales + size_t(out) * (inputs / GROUP);
    device const bfloat* b = biases + size_t(out) * (inputs / GROUP);
    device const float* in = x + size_t(first) * inputs;
    float total[MOST_ROWS] = {0};
    for (uint block = lane; block < inputs / 8; block += LANES) {
        const Eight q = unpack(packed + block * BITS);
        const uint g = block * 8 / GROUP;
        const float scale = s[g], bias = b[g];
        const float4 low = q.a * scale + bias, high = q.b * scale + bias;
        for (uint r = 0; r < ROWS; ++r) {
            device const float* v = in + size_t(r) * inputs + block * 8;
            total[r] += dot(low, four(v)) + dot(high, four(v + 4));
        }
    }
    for (uint r = 0; r < ROWS; ++r) y[size_t(first + r) * outputs + out] = finish(simd_sum(total[r]));
}

constant uint TILE = 64;

kernel void quantized_matmul_tiles(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    device const uint* experts [[buffer(5), function_constant(GATHER)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* tiles [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint first = (group.x * simds + simd) * 8;
    if (first >= outputs) return;
    const uint local = lane / 4, part = lane % 4 * 2;
    size_t out = first + local;
    if (GATHER) out += size_t(experts[group.y]) * outputs;
    device const uchar* packed = (device const uchar*)(weight + out * (inputs * BITS / 32));
    device const bfloat* s = scales + out * (inputs / GROUP);
    device const bfloat* b = biases + out * (inputs / GROUP);
    device const float* in = x + size_t(group.y) * 8 * inputs;
    threadgroup float* tile = tiles + simd * 8 * TILE;
    threadgroup float4* mine = (threadgroup float4*)(tile + local * TILE + part * 8);
    simdgroup_float8x8 total = simdgroup_float8x8(0);
    for (uint at = 0; at < inputs; at += TILE) {
        const float scale = s[at / GROUP], bias = b[at / GROUP];
        const uint block = at / 8 + part;
        const Sixteen q = unpack_sixteen(packed + block * BITS);
        mine[0] = q.a * scale + bias;
        mine[1] = q.b * scale + bias;
        mine[2] = q.c * scale + bias;
        mine[3] = q.d * scale + bias;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            simdgroup_float8x8 w, v;
            simdgroup_load(w, tile + k, TILE, ulong2(0), true);
            simdgroup_load(v, in + at + k, inputs);
            simdgroup_multiply_accumulate(total, v, w, total);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(total, y + size_t(group.y) * 8 * outputs + first, outputs);
}

kernel void quantized_matmul_wide(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    device const uint* experts [[buffer(5), function_constant(GATHER)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* tiles [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint first = (group.x * simds + simd) * 8;
    if (first >= outputs) return;
    const uint local = lane / 4, part = lane % 4 * 2;
    size_t out = first + local;
    if (GATHER) out += size_t(experts[group.y]) * outputs;
    device const uchar* packed = (device const uchar*)(weight + out * (inputs * BITS / 32));
    device const bfloat* s = scales + out * (inputs / GROUP);
    device const bfloat* b = biases + out * (inputs / GROUP);
    device const float* in = x + size_t(group.y) * 32 * inputs;
    threadgroup float* tile = tiles + simd * 8 * TILE;
    threadgroup float4* mine = (threadgroup float4*)(tile + local * TILE + part * 8);
    simdgroup_float8x8 total[4];
    for (uint r = 0; r < 4; ++r) total[r] = simdgroup_float8x8(0);
    for (uint at = 0; at < inputs; at += TILE) {
        const float scale = s[at / GROUP], bias = b[at / GROUP];
        const uint block = at / 8 + part;
        const Sixteen q = unpack_sixteen(packed + block * BITS);
        mine[0] = q.a * scale + bias;
        mine[1] = q.b * scale + bias;
        mine[2] = q.c * scale + bias;
        mine[3] = q.d * scale + bias;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            simdgroup_float8x8 w;
            simdgroup_load(w, tile + k, TILE, ulong2(0), true);
            for (uint r = 0; r < 4; ++r) {
                simdgroup_float8x8 v;
                simdgroup_load(v, in + size_t(r) * 8 * inputs + at + k, inputs);
                simdgroup_multiply_accumulate(total[r], v, w, total[r]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 4; ++r) simdgroup_store(total[r], y + (size_t(group.y) * 4 + r) * 8 * outputs + first, outputs);
}

kernel void quantized_matmul_split(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* tiles [[threadgroup(0)]],
    threadgroup float* sums [[threadgroup(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint first = group.x * 8;
    const uint local = lane / 4, part = lane % 4 * 2;
    const size_t out = first + local;
    device const uchar* packed = (device const uchar*)(weight + out * (inputs * BITS / 32));
    device const bfloat* s = scales + out * (inputs / GROUP);
    device const bfloat* b = biases + out * (inputs / GROUP);
    device const float* in = x + size_t(group.y) * 8 * inputs;
    threadgroup float* tile = tiles + simd * 8 * TILE;
    threadgroup float4* mine = (threadgroup float4*)(tile + local * TILE + part * 8);
    simdgroup_float8x8 total = simdgroup_float8x8(0);
    for (uint at = simd * TILE; at < inputs; at += simds * TILE) {
        const float scale = s[at / GROUP], bias = b[at / GROUP];
        const uint block = at / 8 + part;
        const Sixteen q = unpack_sixteen(packed + block * BITS);
        mine[0] = q.a * scale + bias;
        mine[1] = q.b * scale + bias;
        mine[2] = q.c * scale + bias;
        mine[3] = q.d * scale + bias;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            simdgroup_float8x8 w, v;
            simdgroup_load(w, tile + k, TILE, ulong2(0), true);
            simdgroup_load(v, in + at + k, inputs);
            simdgroup_multiply_accumulate(total, v, w, total);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(total, sums + simd * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint me = simd * LANES + lane;
    if (me >= 64) return;
    float sum = 0;
    for (uint i = 0; i < simds; ++i) sum += sums[i * 64 + me];
    y[size_t(group.y * 8 + me / 8) * outputs + first + me % 8] = finish(sum);
}

kernel void dense_matmul(
    device const bfloat* weight [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint out = group.x * simds + simd;
    if (out >= outputs) return;
    const uint first = group.y * ROWS;
    device const bfloat* w = weight + size_t(out) * inputs;
    device const float* in = x + size_t(first) * inputs;
    float total[MOST_ROWS] = {0};
    for (uint i = lane * 4; i < inputs; i += LANES * 4) {
        const float4 v = float4(w[i], w[i + 1], w[i + 2], w[i + 3]);
        for (uint r = 0; r < ROWS; ++r) total[r] += dot(v, four(in + size_t(r) * inputs + i));
    }
    for (uint r = 0; r < ROWS; ++r) y[size_t(first + r) * outputs + out] = simd_sum(total[r]);
}

kernel void centered_norm(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], groups = p[1];
    const float eps = as_type<float>(p[2]);
    const size_t start = (size_t(group.y) * groups + group.x) * width;
    device const float4* in = (device const float4*)(x + start);
    device const bfloat4* w = (device const bfloat4*)(weight + group.x * width);
    device float4* out = (device float4*)(y + start);
    float total = 0;
    for (uint i = lane; i < width / 4; i += LANES) total += dot(in[i], in[i]);
    const float scale = rsqrt(simd_sum(total) / width + eps);
    for (uint i = lane; i < width / 4; i += LANES) out[i] = in[i] * scale * (CENTER + float4(w[i]));
}

kernel void squash(
    device float* x [[buffer(0)]],
    constant uint* p [[buffer(16)]],
    uint i [[thread_position_in_grid]])
{
    const float v = x[i] / float(p[0]);
    x[i] = v * sigmoid(v);
}

kernel void hyper_mix(
    device const float* normed [[buffer(0)]],
    device const float* mix [[buffer(1)]],
    device float* mixed [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], streams = p[1];
    float total = 0;
    for (uint s = 0; s < streams; ++s) {
        const size_t i = (size_t(at.y) * streams + s) * width + at.x;
        total += sigmoid(mix[i]) * normed[i];
    }
    mixed[size_t(at.y) * width + at.x] = total / float(streams);
}

kernel void hyper_blend(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* low [[buffer(3)]],
    device const float* normed [[buffer(4)]],
    device float* mixed [[buffer(5)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], width = p[1], streams = p[2];
    const uint at = group.x * simds + simd;
    if (at >= width) return;
    const uint first = group.y * ROWS;
    device const float* in = low + size_t(first) * inputs;
    float mix[MOST_ROWS] = {0};
    for (uint stream = 0; stream < streams; ++stream) {
        const size_t out = size_t(stream) * width + at;
        device const uchar* packed = (device const uchar*)(weight + out * (inputs * BITS / 32));
        device const bfloat* s = scales + out * (inputs / GROUP);
        device const bfloat* b = biases + out * (inputs / GROUP);
        float total[MOST_ROWS] = {0};
        for (uint block = lane; block < inputs / 8; block += LANES) {
            const Eight q = unpack_fast(packed + block * BITS);
            const uint g = block * 8 / GROUP;
            const float scale = s[g], bias = b[g];
            const float4 a = q.a * scale + bias, c = q.b * scale + bias;
            for (uint r = 0; r < ROWS; ++r) {
                device const float* v = in + size_t(r) * inputs + block * 8;
                total[r] += dot(a, four(v)) + dot(c, four(v + 4));
            }
        }
        for (uint r = 0; r < ROWS; ++r) mix[r] += sigmoid(simd_sum(total[r])) * normed[size_t(first + r) * streams * width + out];
    }
    if (lane != 0) return;
    for (uint r = 0; r < ROWS; ++r) mixed[size_t(first + r) * width + at] = mix[r] / float(streams);
}

constant uint NORM_PARTS = 4;

kernel void write_norm(
    device float* hyper [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    device const bfloat* weight [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* sums [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], streams = p[1];
    const float share = 2.0f * sigmoid(inject[group.y * streams + group.x] / float(streams));
    const size_t start = (size_t(group.y) * streams + group.x) * width;
    device float4* state = (device float4*)(hyper + start);
    device const float4* add = (device const float4*)(branch + size_t(group.y) * width);
    device const bfloat4* w = (device const bfloat4*)(weight + group.x * width);
    device float4* out = (device float4*)(y + start);
    const uint first = simd * LANES + lane, step = NORM_PARTS * LANES;
    float total = 0;
    for (uint i = first; i < width / 4; i += step) {
        const float4 v = state[i] + share * add[i];
        state[i] = v;
        total += dot(v, v);
    }
    total = simd_sum(total);
    if (lane == 0) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    total = 0;
    for (uint i = 0; i < NORM_PARTS; ++i) total += sums[i];
    const float scale = rsqrt(total / width + as_type<float>(p[2]));
    for (uint i = first; i < width / 4; i += step) out[i] = state[i] * scale * (1.0f + float4(w[i]));
}

kernel void hyper_write(
    device float* hyper [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint3 at [[thread_position_in_grid]])
{
    const uint width = p[0], streams = p[1];
    const float weight = 2.0f * sigmoid(inject[at.z * streams + at.y] / float(streams));
    hyper[(size_t(at.z) * streams + at.y) * width + at.x] += weight * branch[size_t(at.z) * width + at.x];
}

kernel void copy_floats(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    y[i] = x[i];
}

kernel void copy_columns(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    y[size_t(at.y) * p[1] + at.x] = x[size_t(at.y) * p[0] + at.x];
}

kernel void store_half(
    device const float* x [[buffer(0)]],
    device half* y [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    y[i] = half(x[i]);
}

kernel void add_floats(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    y[i] += x[i];
}

kernel void causal_conv(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint channels = p[0], taps = p[1], dilation = p[2];
    float total = 0;
    for (uint k = 0; k < taps; ++k)
        total += x[size_t(at.y + k * dilation) * channels + at.x] * float(weight[at.x * taps + k]);
    y[size_t(at.y) * channels + at.x] = total * sigmoid(total);
}

kernel void unit_norm(
    device float* x [[buffer(0)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], heads = p[1], stride = p[2];
    device float* row = x + size_t(at.y) * stride + at.x * width;
    const float scale = at.x < heads ? rsqrt(float(width)) : 1.0f;
    device float4* in = (device float4*)row;
    float total = 0;
    for (uint i = lane; i < width / 4; i += LANES) total += dot(in[i], in[i]);
    const float factor = rsqrt(simd_sum(total) + 1e-6f) * scale;
    for (uint i = lane; i < width / 4; i += LANES) in[i] *= factor;
}

kernel void gated_delta(
    device const float* qkv [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* write [[buffer(2)]],
    device const bfloat* log_rate [[buffer(3)]],
    device const bfloat* rate_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint rows = p[0], key_heads = p[1], value_heads = p[2], key_width = p[3], value_width = p[4];
    const uint dv = (group.x * simds + simd) * 4;
    if (dv >= value_width) return;
    const uint head = group.y;
    const uint key_head = head / (value_heads / key_heads);
    const uint stride = 2 * key_heads * key_width + value_heads * value_width;
    const float rate = exp(float(log_rate[head]));
    const float bias = float(rate_bias[head]);
    device float* kept = state + (size_t(head) * value_width + dv) * key_width;
    float4 local[16];
    const uint held = key_width / LANES;
    for (uint i = 0; i < held; ++i) {
        for (uint j = 0; j < 4; ++j) local[i][j] = kept[j * key_width + i * LANES + lane];
    }
    for (uint t = 0; t < rows; ++t) {
        device const float* q = qkv + size_t(t) * stride + key_head * key_width;
        device const float* k = q + key_heads * key_width;
        const float4 v = four(qkv + size_t(t) * stride + 2 * key_heads * key_width + head * value_width + dv);
        const float a = decay[t * value_heads + head] + bias;
        const float keep = exp(-rate * (max(a, 0.0f) + log(1.0f + exp(-abs(a)))));
        const float beta = sigmoid(write[t * value_heads + head]);
        float4 found = 0;
        for (uint i = 0; i < held; ++i) {
            local[i] *= keep;
            found += local[i] * k[i * LANES + lane];
        }
        const float4 delta = (v - simd_sum(found)) * beta;
        float4 read = 0;
        for (uint i = 0; i < held; ++i) {
            local[i] += delta * k[i * LANES + lane];
            read += local[i] * q[i * LANES + lane];
        }
        read = simd_sum(read);
        if (lane < 4) y[(size_t(t) * value_heads + head) * value_width + dv + lane] = read[lane];
    }
    for (uint i = 0; i < held; ++i) {
        for (uint j = 0; j < 4; ++j) kept[j * key_width + i * LANES + lane] = local[i][j];
    }
}

kernel void gated_norm(
    device float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], heads = p[1];
    const size_t start = (size_t(at.y) * heads + at.x) * width;
    device float4* in = (device float4*)(x + start);
    device const float4* open = (device const float4*)(gate + start);
    device const bfloat4* w = (device const bfloat4*)weight;
    float total = 0;
    for (uint i = lane; i < width / 4; i += LANES) total += dot(in[i], in[i]);
    const float scale = rsqrt(simd_sum(total) / width + as_type<float>(p[2]));
    for (uint i = lane; i < width / 4; i += LANES) in[i] *= scale * float4(w[i]) / (1.0f + exp(-open[i]));
}

kernel void head_norm_rotate(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    device const float* rates [[buffer(3)]],
    device const uint* axes [[buffer(4)]],
    device const uint* places [[buffer(5)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], heads = p[1], row_stride = p[2], head_stride = p[3], rotated = p[4];
    const float eps = as_type<float>(p[5]);
    device const float* in = x + size_t(at.y) * row_stride + at.x * head_stride;
    device float* out = y + (size_t(at.y) * heads + at.x) * width;
    float total = 0;
    for (uint i = lane; i < width; i += LANES) total += in[i] * in[i];
    const float scale = rsqrt(simd_sum(total) / width + eps);
    for (uint i = rotated + lane; i < width; i += LANES) out[i] = in[i] * scale * (CENTER + float(weight[i]));
    const uint half_width = rotated / 2;
    for (uint i = lane; i < half_width; i += LANES) {
        const float angle = float(places[at.y * 3 + axes[i]]) * rates[i];
        const float c = precise::cos(angle), s = precise::sin(angle);
        const float a = in[i] * scale * (CENTER + float(weight[i]));
        const float b = in[i + half_width] * scale * (CENTER + float(weight[i + half_width]));
        out[i] = a * c - b * s;
        out[i + half_width] = b * c + a * s;
    }
}

kernel void pool_blocks(
    device const float* keys [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], ratio = p[1];
    float total = 0;
    for (uint i = 0; i < ratio; ++i) total += keys[size_t(at.y * ratio + i) * width + at.x];
    pooled[size_t(at.y) * width + at.x] = total / float(ratio);
}

kernel void score_blocks(
    device const float4* queries [[buffer(0)]],
    device const float4* blocks [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0] / 4, heads = p[1], count = p[2];
    device const float4* key = blocks + size_t(at.x) * width;
    float total = 0;
    for (uint h = 0; h < heads; ++h) {
        device const float4* q = queries + (size_t(at.y) * heads + h) * width;
        float product = 0;
        for (uint i = 0; i < width; ++i) product += dot(q[i], key[i]);
        total += max(product, 0.0f);
    }
    scores[size_t(at.y) * count + at.x] = total;
}

constant uint BINS = 2048;
constant uint PICKERS = 256;

kernel void score_tiles(
    device const float* queries [[buffer(0)]],
    device const float* blocks [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[threadgroup_position_in_grid]],
    threadgroup float* held [[threadgroup(0)]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], heads = p[1], count = p[2];
    const uint together = heads == 4 ? 2 : 1;
    const uint first = min(at.x * 8, count - 8);
    const uint row = at.y * together;
    float totals[1] = {0};
    const uint block = lane % 8, part = lane / 8;
    for (uint group = 0; group < max(heads / 8, 1u); ++group) {
        simdgroup_float8x8 found = simdgroup_float8x8(0);
        device const float* q = queries + (size_t(row) * heads + group * 8) * width;
        device const float* k = blocks + size_t(first) * width;
        for (uint i = 0; i < width; i += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, q + i, width);
            simdgroup_load(b, k + i, width, ulong2(0), true);
            simdgroup_multiply_accumulate(found, a, b, found);
        }
        simdgroup_store(found, held, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (part < together) {
            for (uint h = 0; h < 8 / together; ++h) totals[0] += max(held[(part * 4 + h) * 8 + block], 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part < together) scores[size_t(row + part) * count + first + block] = totals[0];
}

kernel void select_blocks(
    device const uint* scores [[buffer(0)]],
    device uint* selected [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    threadgroup atomic_uint* bins [[threadgroup(0)]],
    threadgroup uint* counts [[threadgroup(1)]],
    threadgroup uint* range [[threadgroup(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint me = simd * 32 + lane;
    const uint count = p[0], budget = p[1];
    const uint complete = (p[2] + row + 1) / p[3];
    if (complete <= budget) return;
    device const uint* s = scores + size_t(row) * count;
    device uint* out = selected + size_t(row) * budget;
    const uint from = uint(ulong(complete) * me / PICKERS), to = uint(ulong(complete) * (me + 1) / PICKERS);
    if (me == 0) { range[0] = 0; range[1] = 20; range[2] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint width = 32;
    for (uint shift = range[1]; ; shift = shift > 11 ? shift - 11 : 0) {
        for (uint i = me; i < BINS; i += PICKERS) atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint base = range[0];
        for (uint i = from; i < to; ++i) {
            const uint v = s[i];
            if (width < 32 && (v >> width) != (base >> width)) continue;
            atomic_fetch_add_explicit(&bins[(v - base) >> shift], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mine = 0;
        for (uint i = 0; i < BINS / PICKERS; ++i) mine += atomic_load_explicit(&bins[me * (BINS / PICKERS) + i], memory_order_relaxed);
        counts[me] = mine;
        const uint together = simd_sum(mine);
        if (lane == 0) counts[PICKERS + simd] = together;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me == 0) {
            uint above = range[2], group = PICKERS / 32 - 1;
            for (; group > 0 && above + counts[PICKERS + group] < budget; --group) above += counts[PICKERS + group];
            uint part = group * 32 + 31;
            for (; part > group * 32 && above + counts[part] < budget; --part) above += counts[part];
            uint bin = (part + 1) * (BINS / PICKERS) - 1;
            for (; bin > part * (BINS / PICKERS); --bin) {
                const uint here = atomic_load_explicit(&bins[bin], memory_order_relaxed);
                if (above + here >= budget) break;
                above += here;
            }
            range[0] = base + (bin << shift);
            range[2] = above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shift == 0) break;
        width = shift;
    }
    const uint edge = range[0], ties = budget - range[2];
    uint above = 0, level = 0;
    for (uint i = from; i < to; ++i) { above += s[i] > edge; level += s[i] == edge; }
    const uint2 found = uint2(above, level);
    const uint2 together = simd_sum(found);
    if (lane == 0) { counts[simd] = together.x; counts[PICKERS + simd] = together.y; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 before = simd_prefix_exclusive_sum(found);
    for (uint i = 0; i < simd; ++i) before += uint2(counts[i], counts[PICKERS + i]);
    uint place = before.x + min(ties, before.y), left = min(level, ties - min(ties, before.y));
    for (uint i = from; i < to; ++i) {
        const bool tied = s[i] == edge && left > 0;
        left -= tied;
        if (s[i] > edge || tied) out[place++] = i;
    }
}

constant uint ATTENTION_SIMDS = 8;
constant uint ATTENTION_WIDTH = 256;

kernel void attention(
    device const float* queries [[buffer(0)]],
    device const half* keys [[buffer(1)]],
    device const half* values [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* selected [[buffer(4), function_constant(SPARSE)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* partial [[threadgroup(0)]],
    threadgroup float* peaks [[threadgroup(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], heads = p[1], key_heads = p[2], past = p[3], ratio = p[4], budget = p[5], segments = p[7], window = p[8];
    const uint head = group.x / segments, segment = group.x % segments, row = group.y;
    const uint key_head = head / (heads / key_heads);
    const uint end = WHOLE ? past : past + row + 1;
    const uint complete = end / ratio;
    const bool sparse = SPARSE && complete > budget;
    const uint quads = width / 4;
    const uint held = lane < quads ? (quads - lane - 1) / LANES + 1 : 0;
    device const float4* q = (device const float4*)(queries + (size_t(row) * heads + head) * width);
    const float scale = rsqrt(float(width));
    float4 query[ATTENTION_WIDTH / LANES / 4], out[ATTENTION_WIDTH / LANES / 4];
    for (uint i = 0; i < ATTENTION_WIDTH / LANES / 4; ++i) out[i] = 0;
    for (uint i = 0; i < held; ++i) query[i] = q[i * LANES + lane] * scale;
    float peak = -INFINITY, total = 0;
    const uint stride = segments * ATTENTION_SIMDS;
    const uint listed = sparse ? budget : 0;
    const uint tail = sparse ? complete : 0;
    const uint fours = listed + (end - tail * 4 + 3) / 4;
    const uint low = !sparse && end > window ? (end - window) / 4 / stride * stride : 0;
    device const uint* list = SPARSE ? selected + size_t(row) * budget : nullptr;
    const size_t step = size_t(key_heads) * width;
    for (uint four = low + segment * ATTENTION_SIMDS + simd; four < fours; four += stride) {
        uint at = four * 4;
        if (SPARSE && sparse) at = (four < listed ? list[four] : tail + four - listed) * 4;
        const uint4 place = at + uint4(0, 1, 2, 3);
        const size_t start = size_t(at) * step + key_head * width;
        device const half4* key = (device const half4*)(keys + start) + lane;
        device const half4* value = (device const half4*)(values + start) + lane;
        const size_t next = step / 4;
        float4 scores = 0;
        for (uint i = 0; i < held; ++i) {
            const uint j = i * LANES;
            scores += float4(dot(query[i], float4(key[j])), dot(query[i], float4(key[next + j])),
                             dot(query[i], float4(key[2 * next + j])), dot(query[i], float4(key[3 * next + j])));
        }
        scores = select(float4(-INFINITY), simd_sum(scores), place < end && place + window >= end);
        const float best = max(max(scores.x, scores.y), max(scores.z, scores.w));
        if (best == -INFINITY) continue;
        if (best > peak) {
            const float fade = exp(peak - best);
            total *= fade;
            for (uint i = 0; i < held; ++i) out[i] *= fade;
            peak = best;
        }
        const float4 weight = exp(scores - peak);
        total += dot(weight, 1.0f);
        for (uint i = 0; i < held; ++i) {
            const uint j = i * LANES;
            out[i] += weight.x * float4(value[j]) + weight.y * float4(value[next + j]) + weight.z * float4(value[2 * next + j])
                + weight.w * float4(value[3 * next + j]);
        }
    }
    threadgroup float4* kept = (threadgroup float4*)partial;
    for (uint i = 0; i < held; ++i) kept[simd * quads + i * LANES + lane] = out[i];
    if (lane == 0) { peaks[simd] = peak; peaks[ATTENTION_SIMDS + simd] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    float top = -INFINITY, sum = 0;
    for (uint s = 0; s < ATTENTION_SIMDS; ++s) top = max(top, peaks[s]);
    for (uint i = 0; i < held; ++i) out[i] = 0;
    for (uint s = 0; s < ATTENTION_SIMDS; ++s) {
        if (peaks[s] == -INFINITY) continue;
        const float fade = exp(peaks[s] - top);
        sum += fade * peaks[ATTENTION_SIMDS + s];
        for (uint i = 0; i < held; ++i) out[i] += fade * kept[s * quads + i * LANES + lane];
    }
    device float* to = y + ((size_t(row) * heads + head) * segments + segment) * (width + 2);
    for (uint i = 0; i < held; ++i) {
        for (uint j = 0; j < 4; ++j) to[(i * LANES + lane) * 4 + j] = out[i][j];
    }
    if (lane == 0) { to[width] = top; to[width + 1] = sum; }
}

kernel void join_attention(
    device const float* parts [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const float* gate [[buffer(2), function_constant(GATED)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], heads = p[1], segments = p[2];
    const uint head = at.x / width, i = at.x % width;
    const size_t from = (size_t(at.y) * heads + head) * segments * (width + 2);
    float top = -INFINITY, total = 0, sum = 0;
    for (uint s = 0; s < segments; ++s) top = max(top, parts[from + s * (width + 2) + width]);
    for (uint s = 0; s < segments; ++s) {
        device const float* part = parts + from + s * (width + 2);
        if (part[width] == -INFINITY) continue;
        const float fade = exp(part[width] - top);
        sum += fade * part[width + 1];
        total += fade * part[i];
    }
    float open = 1;
    if (GATED) open = sigmoid(gate[(size_t(at.y) * heads + head) * 2 * width + width + i]);
    y[size_t(at.y) * heads * width + at.x] = total / sum * open;
}

kernel void route(
    device const float* logits [[buffer(0)]],
    device uint* experts [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint count = p[0], picks = p[1];
    device const float* in = logits + size_t(row) * count;
    float held[ROUTED / LANES];
    uint holding = 0;
    for (uint e = lane; e < count; e += LANES) held[holding++] = in[e];
    float top = 0, total = 0;
    float chosen[PICKED];
    for (uint k = 0; k < picks; ++k) {
        float mine = -INFINITY;
        uint at = 0;
        for (uint i = 0; i < holding; ++i) {
            if (held[i] > mine) { mine = held[i]; at = i; }
        }
        const float best = simd_max(mine);
        const uint expert = simd_min(mine == best && holding > 0 ? at * LANES + lane : UINT_MAX);
        if (expert == at * LANES + lane && holding > 0) held[at] = -INFINITY;
        if (k == 0) top = best;
        chosen[k] = exp(best - top);
        total += chosen[k];
        if (lane == 0) experts[row * picks + k] = expert;
    }
    if (lane == 0) {
        for (uint k = 0; k < picks; ++k) weights[row * picks + k] = chosen[k] / total;
    }
}

kernel void gate_units(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    gate[i] = gate[i] * sigmoid(gate[i]) * up[i];
}

kernel void to_neural(
    device const float* x [[buffer(0)]],
    device half* y [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], rows = p[1], part = at.y / rows;
    y[(size_t(part) * width + at.x) * rows + at.y % rows] = half(x[size_t(at.y) * width + at.x]);
}

kernel void from_neural(
    device const half* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], rows = p[1], part = at.y / rows;
    y[size_t(at.y) * width + at.x] = x[(size_t(part) * width + at.x) * rows + at.y % rows];
}

kernel void pick_rows(
    device const float* x [[buffer(0)]],
    device const uint* sources [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    y[size_t(at.y) * p[0] + at.x] = x[size_t(sources[at.y]) * p[0] + at.x];
}

kernel void blend_experts(
    device const float* expert [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* shared [[buffer(2)]],
    device const float* shared_gate [[buffer(3)]],
    device float* y [[buffer(4)]],
    device const uint* places [[buffer(5), function_constant(GATHER)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], picks = p[1];
    float total = sigmoid(shared_gate[at.y]) * shared[size_t(at.y) * width + at.x];
    for (uint k = 0; k < picks; ++k) {
        size_t place = size_t(at.y) * picks + k;
        if (GATHER) place = places[place];
        total += weights[at.y * picks + k] * expert[place * width + at.x];
    }
    y[size_t(at.y) * width + at.x] = total;
}

kernel void recall(
    device const float* keys [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], streams = p[1];
    const size_t start = (size_t(group.y) * streams + group.x) * width;
    float total = 0;
    for (uint i = lane; i < width; i += LANES) total += keys[start + i] * queries[start + i];
    const float match = simd_sum(total) * rsqrt(float(width));
    const float gate = sigmoid(sign(match) * sqrt(max(abs(match), 1e-6f)));
    for (uint i = lane; i < width; i += LANES) y[start + i] = gate * values[size_t(group.y) * width + i];
}

kernel void local_conv(
    device const float* x [[buffer(0)]],
    device const float* shift [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], taps = p[1], group = p[2], side = p[3];
    const uint groups = width / group;
    device const float* change = shift + (size_t(at.y) * 2 + side) * taps * groups;
    float total = 0;
    for (uint k = 0; k < taps && k <= at.y; ++k) {
        const float weight = float(base[(side * taps + k) * width + at.x]) + change[k * groups + at.x / group];
        total += weight * x[size_t(at.y - k) * width + at.x];
    }
    y[size_t(at.y) * width + at.x] = total;
}

kernel void add_bias(
    device const bfloat* bias [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    y[size_t(at.y) * p[0] + at.x] += float(bias[at.x]);
}

kernel void layer_norm(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0];
    device const float* in = x + size_t(group.y) * width;
    device float* out = y + size_t(group.y) * width;
    float total = 0, squares = 0;
    for (uint i = lane; i < width; i += LANES) total += in[i];
    const float mean = simd_sum(total) / width;
    for (uint i = lane; i < width; i += LANES) squares += (in[i] - mean) * (in[i] - mean);
    const float scale = rsqrt(simd_sum(squares) / width + 1e-6f);
    for (uint i = lane; i < width; i += LANES) out[i] = (in[i] - mean) * scale * float(weight[i]) + float(bias[i]);
}

kernel void gelu(
    device float* x [[buffer(0)]],
    constant uint* p [[buffer(16)]],
    uint i [[thread_position_in_grid]])
{
    const float v = x[i];
    if (p[0] == 1) {
        x[i] = 0.5f * v * (1.0f + precise::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        return;
    }
    const float z = abs(v) * 0.7071067812f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float tail = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * exp(-z * z);
    x[i] = v > 0 ? v * (1.0f - 0.5f * tail) : v * 0.5f * tail;
}

kernel void turn_patches(
    device const float* joined [[buffer(0)]],
    device const float2* turns [[buffer(1)]],
    device float* queries [[buffer(2)]],
    device half* keys [[buffer(3)]],
    device half* values [[buffer(4)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint width = p[0], heads = p[1], middle = width / 2;
    const size_t wide = size_t(width) * heads;
    device const float* q = joined + size_t(at.y) * 3 * wide + at.x * width;
    device const float* k = q + wide;
    device const float* v = k + wide;
    device const float2* turn = turns + size_t(at.y) * middle;
    const size_t to = size_t(at.y) * wide + at.x * width;
    for (uint i = 0; i < middle; ++i) {
        const float c = turn[i].x, s = turn[i].y;
        queries[to + i] = q[i] * c - q[i + middle] * s;
        queries[to + i + middle] = q[i + middle] * c + q[i] * s;
        keys[to + i] = half(k[i] * c - k[i + middle] * s);
        keys[to + i + middle] = half(k[i + middle] * c + k[i] * s);
    }
    for (uint i = 0; i < width; ++i) values[to + i] = half(v[i]);
}
