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

constant float4 RAW = BITS == 4 ? float4(16777216.0f, 1048576.0f, 16777216.0f, 1048576.0f) : float4(1.0f);

static inline Eight unpack_raw(device const uchar* at) {
    if (BITS == 4) {
        const uint w = *(device const uint*)at, v = w >> 8;
        const half2 a = as_type<half2>(w & 0x000F000F), b = as_type<half2>(w & 0x00F000F0);
        const half2 c = as_type<half2>(v & 0x000F000F), d = as_type<half2>(v & 0x00F000F0);
        return Eight{float4(a.x, b.x, c.x, d.x), float4(a.y, b.y, c.y, d.y)};
    }
    if (BITS == 8) {
        device const uint* w = (device const uint*)at;
        return Eight{float4(as_type<uchar4>(w[0])), float4(as_type<uchar4>(w[1]))};
    }
    return unpack(at);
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
    const Eight q = unpack_raw(at), r = unpack_raw(at + BITS);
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
        const Eight q = unpack_raw(packed + block * BITS);
        const uint g = block * 8 / GROUP;
        total += float(s[g]) * (dot(q.a, low * RAW) + dot(q.b, high * RAW)) + float(b[g]) * (dot(low, 1.0f) + dot(high, 1.0f));
    }
    y[size_t(row) * outputs + out] = finish(simd_sum(total));
}

constant uint OUTS = 4;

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
        const float4 even = low * RAW, odd = high * RAW;
        const uint g = block * 8 / GROUP;
        for (uint o = 0; o < OUTS; ++o) {
            const Eight q = unpack_raw(packed + o * stride + block * BITS);
            total[o] += float(s[o * groups + g]) * (dot(q.a, even) + dot(q.b, odd)) + float(b[o * groups + g]) * plain;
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
            const Eight q = unpack_raw(packed + block * BITS);
            const uint g = block * 8 / GROUP;
            total += float(s[g]) * (dot(q.a, low * RAW) + dot(q.b, high * RAW)) + float(b[g]) * (dot(low, 1.0f) + dot(high, 1.0f));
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
        const float4 even = low * RAW, odd = high * RAW;
        const uint g = block * 8 / GROUP;
        for (uint o = 0; o < OUTS; ++o) {
            const size_t at = set + o * groups + g;
            const Eight a = unpack_raw(gates + o * stride + block * BITS), b = unpack_raw(ups + o * stride + block * BITS);
            gate[o] += float(gate_scales[at]) * (dot(a.a, even) + dot(a.b, odd)) + float(gate_biases[at]) * plain;
            up[o] += float(up_scales[at]) * (dot(b.a, even) + dot(b.b, odd)) + float(up_biases[at]) * plain;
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
        const Eight q = unpack_raw(packed + block * BITS);
        const uint g = block * 8 / GROUP;
        const float4 scale = float(s[g]) * RAW;
        const float bias = b[g];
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
        const float4 scale = float(s[at / GROUP]) * RAW;
        const float bias = b[at / GROUP];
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

struct Packed {
    device const uchar* weight;
    device const bfloat* scales;
    device const bfloat* biases;

    Packed(device const uint* w, device const bfloat* s, device const bfloat* b, size_t out, uint inputs) :
        weight((device const uchar*)w + out * (inputs * BITS / 8)), scales(s + out * (inputs / GROUP)), biases(b + out * (inputs / GROUP)) {}

    void open(threadgroup float* tile, uint at, uint part) const {
        if (BITS == 16) {
            device const bfloat4* from = (device const bfloat4*)(weight + (at + part * 8) * 2);
            threadgroup float4* mine = (threadgroup float4*)(tile + part * 8);
            for (uint i = 0; i < 4; ++i) mine[i] = float4(from[i]);
            return;
        }
        const float4 scale = float(scales[at / GROUP]) * RAW;
        const float bias = biases[at / GROUP];
        const Sixteen q = unpack_sixteen(weight + (at / 8 + part) * BITS);
        threadgroup float4* mine = (threadgroup float4*)(tile + part * 8);
        mine[0] = q.a * scale + bias;
        mine[1] = q.b * scale + bias;
        mine[2] = q.c * scale + bias;
        mine[3] = q.d * scale + bias;
    }
};

#define FOUR(DO) DO(0) DO(1) DO(2) DO(3)
#define LOAD_WEIGHT(c) simdgroup_float8x8 w##c; simdgroup_load(w##c, tile + c * 8 * TILE + k, TILE, ulong2(0), true);
#define ROW(r) in + r * 8 * size_t(inputs) + at + k, inputs
#define TO(r, c) y + size_t(row + r * 8) * outputs + first + c * 8, outputs

kernel void quantized_matmul_team(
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
    const uint first = group.x * 32, row = (group.y * simds + simd) * 32;
    const uint local = simd * 8 + lane / 4, part = lane % 4 * 2;
    size_t out = first + local;
    if (GATHER) out += size_t(experts[group.y]) * outputs;
    const Packed packed(weight, scales, biases, out, inputs);
    device const float* in = x + size_t(row) * inputs;
#define TOTALS(r) simdgroup_float8x8 a##r(0), b##r(0), c##r(0), d##r(0);
    FOUR(TOTALS)
    for (uint at = 0; at < inputs; at += TILE) {
        threadgroup float* tile = tiles + at / TILE % 2 * 32 * TILE;
        packed.open(tile + local * TILE, at, part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            FOUR(LOAD_WEIGHT)
            simdgroup_float8x8 v;
#define ADD(r) \
            simdgroup_load(v, ROW(r)); \
            simdgroup_multiply_accumulate(a##r, v, w0, a##r); \
            simdgroup_multiply_accumulate(b##r, v, w1, b##r); \
            simdgroup_multiply_accumulate(c##r, v, w2, c##r); \
            simdgroup_multiply_accumulate(d##r, v, w3, d##r);
            FOUR(ADD)
#undef ADD
        }
    }
#define STORE(r) simdgroup_store(a##r, TO(r, 0)); simdgroup_store(b##r, TO(r, 1)); simdgroup_store(c##r, TO(r, 2)); simdgroup_store(d##r, TO(r, 3));
    FOUR(STORE)
#undef STORE
#undef TOTALS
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
    const uint first = (group.x * simds + simd) * 16, row = group.y * 32;
    if (first >= outputs) return;
    const uint local = lane / 4, part = lane % 4 * 2;
    size_t out = first + local;
    if (GATHER) out += size_t(experts[group.y]) * outputs;
    const Packed packed(weight, scales, biases, out, inputs), later(weight, scales, biases, out + 8, inputs);
    device const float* in = x + size_t(row) * inputs;
    threadgroup float* tile = tiles + simd * 16 * TILE;
#define TOTALS(r) simdgroup_float8x8 a##r(0), b##r(0);
    FOUR(TOTALS)
    for (uint at = 0; at < inputs; at += TILE) {
        packed.open(tile + local * TILE, at, part);
        later.open(tile + (local + 8) * TILE, at, part);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            LOAD_WEIGHT(0)
            LOAD_WEIGHT(1)
            simdgroup_float8x8 v;
#define ADD(r) \
            simdgroup_load(v, ROW(r)); \
            simdgroup_multiply_accumulate(a##r, v, w0, a##r); \
            simdgroup_multiply_accumulate(b##r, v, w1, b##r);
            FOUR(ADD)
#undef ADD
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#define STORE(r) simdgroup_store(a##r, TO(r, 0)); simdgroup_store(b##r, TO(r, 1));
    FOUR(STORE)
#undef STORE
#undef TOTALS
}

kernel void quantized_matmul_shares(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    device const uint* experts [[buffer(5), function_constant(GATHER)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* tiles [[threadgroup(0)]],
    threadgroup float* sums [[threadgroup(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], outputs = p[1];
    const uint first = group.x * 16, row = group.y * 32;
    const uint local = lane / 4, part = lane % 4 * 2;
    size_t out = first + local;
    if (GATHER) out += size_t(experts[group.y]) * outputs;
    const Packed packed(weight, scales, biases, out, inputs), later(weight, scales, biases, out + 8, inputs);
    device const float* in = x + size_t(row) * inputs;
    threadgroup float* tile = tiles + simd * 16 * TILE;
#define TOTALS(r) simdgroup_float8x8 a##r(0), b##r(0);
    FOUR(TOTALS)
    for (uint at = simd * TILE; at < inputs; at += simds * TILE) {
        packed.open(tile + local * TILE, at, part);
        later.open(tile + (local + 8) * TILE, at, part);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            LOAD_WEIGHT(0)
            LOAD_WEIGHT(1)
            simdgroup_float8x8 v;
#define ADD(r) \
            simdgroup_load(v, ROW(r)); \
            simdgroup_multiply_accumulate(a##r, v, w0, a##r); \
            simdgroup_multiply_accumulate(b##r, v, w1, b##r);
            FOUR(ADD)
#undef ADD
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sum = sums + simd * 512;
#define STORE(r) simdgroup_store(a##r, sum + r * 128, 16); simdgroup_store(b##r, sum + r * 128 + 8, 16);
    FOUR(STORE)
#undef STORE
#undef TOTALS
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * LANES + lane; i < 512; i += simds * LANES) {
        float total = 0;
        for (uint other = 0; other < simds; ++other) total += sums[other * 512 + i];
        y[size_t(row + i / 16) * outputs + first + i % 16] = total;
    }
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
        const float4 scale = float(s[at / GROUP]) * RAW;
        const float bias = b[at / GROUP];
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
            const Eight q = unpack_raw(packed + block * BITS);
            const uint g = block * 8 / GROUP;
            const float4 scale = float(s[g]) * RAW;
            const float bias = b[g];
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

kernel void hyper_blend_tiles(
    device const uint* weight [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* low [[buffer(3)]],
    device const float* normed [[buffer(4)]],
    device float* mixed [[buffer(5)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* tiles [[threadgroup(0)]],
    threadgroup float* sums [[threadgroup(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint inputs = p[0], width = p[1], streams = p[2];
    const uint stream = simd % streams, first = (group.x * (simds / streams) + simd / streams) * 8;
    if (first >= width) return;
    const uint local = lane / 4, part = lane % 4 * 2;
    threadgroup float* tile = tiles + simd * 8 * TILE;
    threadgroup float* sum = sums + simd * 64;
    const Packed packed(weight, scales, biases, size_t(stream) * width + first + local, inputs);
    simdgroup_float8x8 total(0);
    for (uint at = 0; at < inputs; at += TILE) {
        packed.open(tile + local * TILE, at, part);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k += 8) {
            simdgroup_float8x8 w, v;
            simdgroup_load(w, tile + k, TILE, ulong2(0), true);
            simdgroup_load(v, low + at + k, inputs);
            simdgroup_multiply_accumulate(total, v, w, total);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(total, sum, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < ROWS * 8; i += LANES) {
        sum[i] = sigmoid(sum[i]) * normed[(size_t(i / 8) * streams + stream) * width + first + i % 8];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stream != 0) return;
    for (uint i = lane; i < ROWS * 8; i += LANES) {
        float mix = 0;
        for (uint other = 0; other < streams; ++other) mix += sum[other * 64 + i];
        mixed[size_t(i / 8) * width + first + i % 8] = mix / float(streams);
    }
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

#define EIGHT(DO) DO(0) DO(1) DO(2) DO(3) DO(4) DO(5) DO(6) DO(7)
#define SIXTEEN(DO) EIGHT(DO) DO(8) DO(9) DO(10) DO(11) DO(12) DO(13) DO(14) DO(15)

constant uint PLAN = 6 * 64;

kernel void delta_tiles(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint* p [[buffer(16)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint stride = p[0];
    device const float4* from = (device const float4*)(x + size_t(at.y) * stride) + at.x;
    *((device float4*)(y + size_t(at.y / 8) * 8 * stride + at.x / 2 * 64 + at.y % 8 * 8) + at.x % 2) = *from;
}

kernel void delta_plan(
    device const float* tiles [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* write [[buffer(2)]],
    device const bfloat* log_rate [[buffer(3)]],
    device const bfloat* rate_bias [[buffer(4)]],
    device float* plan [[buffer(5)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* local [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint key_heads = p[1], value_heads = p[2], key_width = p[3], value_width = p[4];
    const uint head = group.x, block = group.y;
    const uint stride = 2 * key_heads * key_width + value_heads * value_width;
    device const float* q = tiles + size_t(block) * 8 * stride + head / (value_heads / key_heads) * key_width * 8;
    device const float* k = q + key_heads * key_width * 8;
    simdgroup_float8x8 g(0), h(0);
    for (uint j = 0; j < key_width / 8; ++j) {
        simdgroup_float8x8 one, turned, query;
        simdgroup_load(one, k + j * 64, 8);
        simdgroup_load(turned, k + j * 64, 8, ulong2(0), true);
        simdgroup_load(query, q + j * 64, 8, ulong2(0), true);
        simdgroup_multiply_accumulate(g, one, turned, g);
        simdgroup_multiply_accumulate(h, one, query, h);
    }
    threadgroup float* keys = local;
    threadgroup float* asked = local + 64;
    threadgroup float* keeps = local + 128;
    threadgroup float* betas = local + 136;
    simdgroup_store(g, keys, 8);
    simdgroup_store(h, asked, 8);
    if (lane < 8) {
        const size_t at = (size_t(block) * 8 + lane) * value_heads + head;
        const float a = decay[at] + float(rate_bias[head]);
        keeps[lane] = exp(-exp(float(log_rate[head])) * (max(a, 0.0f) + log(1.0f + exp(-abs(a)))));
        betas[lane] = sigmoid(write[at]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 8) return;
    device float* out = plan + (size_t(block) * value_heads + head) * PLAN;
    float faded[8], all = 1, since = 1;
    for (uint t = 0; t < 8; ++t) {
        const float keep = keeps[t];
        float total = t == lane;
        for (uint i = 0; i < t; ++i) {
            faded[i] *= keep;
            total -= faded[i] * keys[i * 8 + t];
        }
        faded[t] = betas[t] * total;
        all *= keep;
        if (t > lane) since *= keep;
        out[lane * 8 + t] = faded[t];
        out[128 + lane * 8 + t] = t >= lane ? since * asked[lane * 8 + t] : 0.0f;
        out[192 + lane * 8 + t] = 0;
        out[256 + lane * 8 + t] = 0;
    }
    float until = 1;
    for (uint t = 0; t <= lane; ++t) until *= keeps[t];
    for (uint t = 0; t < 8; ++t) out[64 + lane * 8 + t] = -until * out[lane * 8 + t];
    out[192 + lane * 9] = until;
    out[256 + lane * 9] = since;
    out[320 + lane] = all;
}

kernel void delta_memory(
    device const float* tiles [[buffer(0)]],
    device const float* plan [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]])
{
    const uint blocks = p[0] / 8, key_heads = p[1], value_heads = p[2], key_width = p[3], value_width = p[4];
    const uint dv = (group.x * simds + simd) * 8, head = group.y;
    if (dv >= value_width) return;
    const uint stride = 2 * key_heads * key_width + value_heads * value_width;
    device const float* q = tiles + head / (value_heads / key_heads) * key_width * 8;
    device const float* k = q + key_heads * key_width * 8;
    device const float* v = tiles + (2 * key_heads * key_width + head * value_width + dv) * 8;
    device const float* steps = plan + head * PLAN;
    device float* kept = state + (size_t(head) * value_width + dv) * key_width;
    device float* out = y + head * value_width + dv;
#define OPEN(j) simdgroup_float8x8 s##j; simdgroup_load(s##j, kept + j * 8, key_width);
    SIXTEEN(OPEN)
#undef OPEN
    float scale = 1;
    for (uint block = 0; block < blocks; ++block) {
        simdgroup_float8x8 found(0), read(0);
#define LOOK(j) { \
            simdgroup_float8x8 turned, query; \
            simdgroup_load(turned, k + j * 64, 8, ulong2(0), true); \
            simdgroup_load(query, q + j * 64, 8, ulong2(0), true); \
            simdgroup_multiply_accumulate(found, s##j, turned, found); \
            simdgroup_multiply_accumulate(read, s##j, query, read); \
        }
        SIXTEEN(LOOK)
#undef LOOK
        simdgroup_float8x8 value, solve, undo, ask, fades, rest;
        simdgroup_load(value, v, 8, ulong2(0), true);
        simdgroup_load(solve, steps, 8);
        simdgroup_load(undo, steps + 64, 8);
        simdgroup_load(ask, steps + 128, 8);
        simdgroup_load(fades, steps + 192, 8);
        simdgroup_load(rest, steps + 256, 8);
        const simdgroup_float8x8 sized(scale);
        simdgroup_float8x8 delta = value * solve, seen = read * sized * fades;
        simdgroup_multiply_accumulate(delta, found * sized, undo, delta);
        simdgroup_multiply_accumulate(seen, delta, ask, seen);
        simdgroup_store(seen, out, value_heads * value_width, ulong2(0), true);
        scale *= steps[320];
        const bool faint = scale < 0.01f;
        if (faint) {
            const simdgroup_float8x8 down(scale);
#define FADE(j) s##j = s##j * down;
            SIXTEEN(FADE)
#undef FADE
            scale = 1;
        }
        const simdgroup_float8x8 change = delta * rest * simdgroup_float8x8(1.0f / scale);
#define LEARN(j) { simdgroup_float8x8 one; simdgroup_load(one, k + j * 64, 8); simdgroup_multiply_accumulate(s##j, change, one, s##j); }
        SIXTEEN(LEARN)
#undef LEARN
        q += 8 * size_t(stride);
        k += 8 * size_t(stride);
        v += 8 * size_t(stride);
        steps += value_heads * PLAN;
        out += 8 * size_t(value_heads) * value_width;
    }
    const simdgroup_float8x8 down(scale);
#define CLOSE(j) simdgroup_store(s##j * down, kept + j * 8, key_width);
    SIXTEEN(CLOSE)
#undef CLOSE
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

constant uint TOGETHER = 256;
constant uint SHARE = TOGETHER / 8;

kernel void attention_tiles(
    device const float* queries [[buffer(0)]],
    device const half* keys [[buffer(1)]],
    device const half* values [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* selected [[buffer(4), function_constant(SPARSE)]],
    constant uint* p [[buffer(16)]],
    threadgroup float* scores [[threadgroup(0)]],
    threadgroup float* seen [[threadgroup(1)]],
    threadgroup float* peaks [[threadgroup(2)]],
    threadgroup half* copies [[threadgroup(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = ATTENTION_WIDTH, heads = p[1], key_heads = p[2], past = p[3], ratio = p[4], budget = p[5];
    const uint key_head = group.x, row = group.y;
    const uint end = past + row + 1, complete = end / ratio;
    const bool sparse = SPARSE && complete > budget;
    const uint listed = sparse ? budget : 0, tail = sparse ? complete : 0;
    const uint fours = listed + (end - tail * 4 + 3) / 4;
    device const uint* list = SPARSE ? selected + size_t(row) * budget : nullptr;
    device const float* q = queries + (size_t(row) * heads + key_head * 8) * width;
    const size_t step = size_t(key_heads) * width;
    const float scale = rsqrt(float(width));
    const uint mine = lane % 8;
    threadgroup half* copy = copies + simd * 8 * 64;
    threadgroup float* sums = peaks + 64;
    float peak[8], total[8];
    for (uint h = 0; h < 8; ++h) { peak[h] = -INFINITY; total[h] = 0; }
    for (uint i = lane + simd * 32; i < 8 * width; i += 256) seen[i] = 0;
    for (uint from = 0; from < fours; from += TOGETHER / 4) {
        float best = -INFINITY;
        for (uint g = simd * (SHARE / 8); g < (simd + 1) * (SHARE / 8); g += 2) {
            threadgroup float* to = scores + g * 8;
            if (from + g * 2 >= fours) {
                for (uint i = lane; i < 128; i += LANES) to[i / 16 * TOGETHER + i % 16] = -INFINITY;
                continue;
            }
            const uint four = from + g * 2 + lane / 8;
            uint at = 0;
            bool valid = four < fours;
            if (valid) {
                at = (SPARSE && sparse ? (four < listed ? list[four] : tail + four - listed) : four) * 4 + lane / 2 % 4;
                valid = at < end;
            }
            device const half4* key = (device const half4*)(keys + size_t(valid ? at : 0) * step + key_head * width) + lane % 2 * 4;
            threadgroup half4* put = (threadgroup half4*)(copy + lane / 2 * 32) + lane % 2 * 4;
            simdgroup_float8x8 found(0), more(0);
            for (uint d = 0; d < width; d += 32) {
                for (uint u = 0; u < 4; ++u) put[u] = key[d / 4 + u];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0; j < 32; j += 8) {
                    simdgroup_float8x8 a;
                    simdgroup_half8x8 b;
                    simdgroup_load(a, q + d + j, width);
                    simdgroup_load(b, copy + j, 32, ulong2(0), true);
                    simdgroup_multiply_accumulate(found, a, b, found);
                    simdgroup_load(b, copy + 256 + j, 32, ulong2(0), true);
                    simdgroup_multiply_accumulate(more, a, b, more);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(found, to, TOGETHER);
            simdgroup_store(more, to + 8, TOGETHER);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint column = lane / 2;
            for (uint h = lane % 2; h < 8; h += 2) to[h * TOGETHER + column] = valid ? to[h * TOGETHER + column] * scale : -INFINITY;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane < 8) {
            for (uint k = simd * SHARE; k < (simd + 1) * SHARE; ++k) best = max(best, scores[lane * TOGETHER + k]);
            peaks[simd * 8 + lane] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fade[8];
        for (uint h = 0; h < 8; ++h) {
            float top = peak[h];
            for (uint s = 0; s < 8; ++s) top = max(top, peaks[s * 8 + h]);
            fade[h] = exp(peak[h] - top);
            peak[h] = top;
        }
        for (uint h = 0; h < 8; ++h) {
            float weight = 0;
            if (lane < SHARE) {
                threadgroup float& score = scores[h * TOGETHER + simd * SHARE + lane];
                weight = exp(score - peak[h]);
                score = weight;
            }
            const float sum = simd_sum(weight);
            if (lane == 0) sums[simd * 8 + h] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; h < 8; ++h) {
            total[h] *= fade[h];
            for (uint s = 0; s < 8; ++s) total[h] += sums[s * 8 + h];
        }
        const uint first = simd * 32;
        for (uint h = lane / 8 ; h < 8; h += 4) {
            threadgroup float4* old = (threadgroup float4*)(seen + h * width + first);
            old[mine] *= fade[h];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a, b, c, d;
        simdgroup_load(a, seen + first, width);
        simdgroup_load(b, seen + first + 8, width);
        simdgroup_load(c, seen + first + 16, width);
        simdgroup_load(d, seen + first + 24, width);
        for (uint g = 0; g < TOGETHER / 8 && from + g * 2 < fours; g += 2) {
            threadgroup half4* put = (threadgroup half4*)(copy + lane / 2 * 32) + lane % 2 * 4;
            const uint four = from + g * 2 + lane / 8;
            uint at = 0;
            if (four < fours) at = (SPARSE && sparse ? (four < listed ? list[four] : tail + four - listed) : four) * 4 + lane / 2 % 4;
            if (at >= end) at = 0;
            device const half4* value = (device const half4*)(values + size_t(at) * step + key_head * width + first) + lane % 2 * 4;
            for (uint u = 0; u < 4; ++u) put[u] = value[u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 w;
            simdgroup_half8x8 v;
            simdgroup_load(w, scores + g * 8, TOGETHER);
#define BLEND(to, j) simdgroup_load(v, copy + j, 32); simdgroup_multiply_accumulate(to, w, v, to);
            BLEND(a, 0) BLEND(b, 8) BLEND(c, 16) BLEND(d, 24)
            simdgroup_load(w, scores + g * 8 + 8, TOGETHER);
            BLEND(a, 256) BLEND(b, 264) BLEND(c, 272) BLEND(d, 280)
#undef BLEND
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(a, seen + first, width);
        simdgroup_store(b, seen + first + 8, width);
        simdgroup_store(c, seen + first + 16, width);
        simdgroup_store(d, seen + first + 24, width);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* to = y + (size_t(row) * heads + key_head * 8 + simd) * (width + 2);
    for (uint i = lane; i < width; i += 32) to[i] = seen[simd * width + i];
    if (lane == 0) { to[width] = peak[simd]; to[width + 1] = total[simd]; }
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

kernel void route_few(
    device const float* logits [[buffer(0)]],
    device uint* experts [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float* in = logits + size_t(row) * 256 + lane;
    float4 a = float4(in[0], in[32], in[64], in[96]), b = float4(in[128], in[160], in[192], in[224]);
    const uint4 first = uint4(0, 1, 2, 3) * LANES + lane, second = first + 4 * LANES;
    float top = 0, total = 0, mine = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 8; ++k) {
        const float4 pairs = max(a, b);
        const float best = simd_max(max(max(pairs.x, pairs.y), max(pairs.z, pairs.w)));
        const uint4 found = min(select(uint4(UINT_MAX), first, a == best), select(uint4(UINT_MAX), second, b == best));
        const uint expert = simd_min(min(min(found.x, found.y), min(found.z, found.w)));
        a = select(a, float4(-INFINITY), first == expert);
        b = select(b, float4(-INFINITY), second == expert);
        if (k == 0) top = best;
        const float chosen = exp(best - top);
        total += chosen;
        if (lane == k) {
            mine = chosen;
            experts[row * 8 + k] = expert;
        }
    }
    if (lane < 8) weights[row * 8 + lane] = mine / total;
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

kernel void loop_norm(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], streams = p[1];
    device const float4* in = (device const float4*)(x + (size_t(group.y) * streams + group.x) * width);
    device const float4* w = (device const float4*)(weight + group.x * width);
    device float4* out = (device float4*)(y + size_t(group.y) * p[3] + group.x * width);
    float total = 0;
    for (uint i = lane; i < width / 4; i += LANES) total += dot(in[i], in[i]);
    const float scale = rsqrt(simd_sum(total) / width + as_type<float>(p[2]));
    for (uint i = lane; i < width / 4; i += LANES) out[i] = in[i] * scale * (1.0f + w[i]);
}

kernel void loop_enter(
    device const float* anchor [[buffer(0)]],
    device const float* joined [[buffer(1)]],
    device const float* change [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* gain [[buffer(4)]],
    device float* state [[buffer(5)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], streams = p[1];
    const float eps = as_type<float>(p[2]);
    const size_t start = (size_t(group.y) * streams + group.x) * width;
    device const float4* a = (device const float4*)(anchor + start);
    device const float4* b = (device const float4*)(joined + start + size_t(group.y) * streams * width);
    device const float4* d = (device const float4*)(change + start);
    device const float4* g = (device const float4*)(gate + group.x * width);
    device const float4* m = (device const float4*)(gain + group.x * width);
    device float4* out = (device float4*)(state + start);
    float3 total = 0;
    for (uint i = lane; i < width / 4; i += LANES) total += float3(dot(a[i], a[i]), dot(b[i], b[i]), dot(d[i], d[i]));
    const float3 size = sqrt(simd_sum(total) / width + eps);
    const float carried = size.x / size.y, changed = size.x / size.z;
    for (uint i = lane; i < width / 4; i += LANES) out[i] = a[i] + g[i] * (b[i] * carried - a[i]) + m[i] * (d[i] * changed);
}

kernel void loop_blend(
    device float* state [[buffer(0)]],
    device const float* change [[buffer(1)]],
    device const float* keep [[buffer(2)]],
    device const float* gain [[buffer(3)]],
    constant uint* p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = p[0], streams = p[1];
    const size_t start = (size_t(group.y) * streams + group.x) * width;
    device float4* x = (device float4*)(state + start);
    device const float4* d = (device const float4*)(change + start);
    device const float4* k = (device const float4*)(keep + group.x * width);
    device const float4* g = (device const float4*)(gain + group.x * width);
    float2 total = 0;
    for (uint i = lane; i < width / 4; i += LANES) total += float2(dot(x[i], x[i]), dot(d[i], d[i]));
    const float2 size = sqrt(simd_sum(total) / width + as_type<float>(p[2]));
    const float changed = size.x / size.y;
    for (uint i = lane; i < width / 4; i += LANES) x[i] = k[i] * x[i] + g[i] * (d[i] * changed);
}
