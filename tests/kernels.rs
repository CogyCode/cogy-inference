use cogy_inference::gpu::{Buffer, Call, Gpu, Shape};
use half::bf16;

const FLOAT: usize = 4;

struct Dice(u32);

impl Dice {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn floats(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| (self.next() % 20001) as f32 / 10000.0 - 1.0).collect()
    }
}

fn floats(gpu: &Gpu, values: &[f32]) -> Buffer {
    let buffer = gpu.buffer(size_of_val(values)).unwrap();
    buffer.write(values);
    buffer
}

fn furthest(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn call<'a>(kernel: &'static str, buffers: &'a [&'a Buffer], parameters: &'a [u32], local: &'a [usize]) -> Call<'a> {
    Call { kernel, shape: Shape::default(), buffers, parameters, local }
}

#[test]
fn every_block_of_a_multiply_agrees() {
    let mut gpu = Gpu::new().unwrap();
    let mut dice = Dice(7);
    let (inputs, outputs, rows) = (1024, 128, 128);
    for bits in [2, 3, 4, 5, 6, 8] {
        let weight = gpu.buffer(inputs * outputs * bits / 8).unwrap();
        weight.write(&(0..inputs * outputs * bits / 32).map(|_| dice.next()).collect::<Vec<_>>());
        let [scales, biases] = [0.01, -0.07].map(|size| {
            let buffer = gpu.buffer(inputs / 64 * outputs * 2).unwrap();
            buffer.write(&dice.floats(inputs / 64 * outputs).iter().map(|v| bf16::from_f32(size * (1.5 + v))).collect::<Vec<_>>());
            buffer
        });
        let x = floats(&gpu, &dice.floats(inputs * rows));
        let shape = Shape { bits: bits as u32, group: 64, ..Shape::default() };
        let parameters = [inputs as u32, outputs as u32];
        let wanted = gpu.buffer(outputs * rows * FLOAT).unwrap();
        let mut pass = gpu.pass().unwrap();
        pass.rows("quantized_matmul_rows", shape, &[&weight, &scales, &biases], [inputs, outputs], &x, &wanted, rows).unwrap();
        pass.finish().unwrap();
        let wanted = wanted.read::<f32>(outputs * rows);
        for (kernel, groups, local) in [
            ("quantized_matmul_team", [outputs / 32, rows / 128, 1], vec![2 * 32 * 64 * FLOAT]),
            ("quantized_matmul_wide", [outputs / 64, rows / 32, 1], vec![4 * 16 * 64 * FLOAT]),
            ("quantized_matmul_shares", [outputs / 16, rows / 32, 1], vec![4 * 16 * 64 * FLOAT, 4 * 512 * FLOAT]),
            ("quantized_matmul_tiles", [outputs / 32, rows / 8, 1], vec![4 * 8 * 64 * FLOAT]),
        ] {
            let y = gpu.buffer(outputs * rows * FLOAT).unwrap();
            let mut pass = gpu.pass().unwrap();
            pass.groups(Call { kernel, shape, buffers: &[&weight, &scales, &biases, &x, &y], parameters: &parameters, local: &local }, groups, 128).unwrap();
            pass.finish().unwrap();
            let far = furthest(&y.read::<f32>(outputs * rows), &wanted);
            assert!(far < 2e-3, "{kernel} with {bits} bits is off by {far}");
        }
    }
}

#[test]
fn memory_in_blocks_matches_one_token_at_a_time() {
    let mut gpu = Gpu::new().unwrap();
    let mut dice = Dice(9);
    let (rows, key_heads, heads, key_width, width) = (64, 16, 32, 128, 128);
    let stride = 2 * key_heads * key_width + heads * width;
    let mut qkv = dice.floats(rows * stride);
    for row in qkv.chunks_exact_mut(stride) {
        for unit in row[..2 * key_heads * key_width].chunks_exact_mut(key_width) {
            let length = unit.iter().map(|v| v * v).sum::<f32>().sqrt();
            unit.iter_mut().for_each(|v| *v /= length);
        }
    }
    let qkv = floats(&gpu, &qkv);
    let [decay, write] = [(); 2].map(|_| floats(&gpu, &dice.floats(rows * heads)));
    let [rate, bias] = [(-7.0, 0.3), (0.0, 0.01)].map(|(from, step)| {
        let buffer = gpu.buffer(heads * 2).unwrap();
        buffer.write(&(0..heads).map(|i| bf16::from_f32(from + step * i as f32)).collect::<Vec<_>>());
        buffer
    });
    let start = dice.floats(heads * width * key_width);
    let parameters = [rows, key_heads, heads, key_width, width].map(|n| n as u32);
    let [(wanted, kept), (found, left)] = [false, true].map(|blocks| {
        let memory = floats(&gpu, &start);
        let y = gpu.buffer(rows * heads * width * FLOAT).unwrap();
        let tiles = gpu.buffer(rows * stride * FLOAT).unwrap();
        let plan = gpu.buffer(rows / 8 * heads * 384 * FLOAT).unwrap();
        let mut pass = gpu.pass().unwrap();
        if blocks {
            pass.threads(call("delta_tiles", &[&qkv, &tiles], &[stride as u32], &[]), [stride / 4, rows, 1]).unwrap();
            pass.groups(call("delta_plan", &[&tiles, &decay, &write, &rate, &bias, &plan], &parameters, &[144 * FLOAT]), [heads, rows / 8, 1], 32).unwrap();
            pass.groups(call("delta_memory", &[&tiles, &plan, &memory, &y], &parameters, &[]), [width / 64, heads, 1], 256).unwrap();
        } else {
            pass.groups(call("gated_delta", &[&qkv, &decay, &write, &rate, &bias, &memory, &y], &parameters, &[]), [width / 32, heads, 1], 256).unwrap();
        }
        pass.finish().unwrap();
        (y.read::<f32>(rows * heads * width), memory.read::<f32>(start.len()))
    });
    assert!(furthest(&wanted, &found) < 1e-4, "answers are off by {}", furthest(&wanted, &found));
    assert!(furthest(&kept, &left) < 1e-4, "the memory is off by {}", furthest(&kept, &left));
}

#[test]
fn shared_keys_give_the_same_attention() {
    let mut gpu = Gpu::new().unwrap();
    let mut dice = Dice(11);
    let (width, heads, key_heads, past, rows, ratio, budget) = (256, 16, 2, 700, 40, 4, 96);
    let blocks = (past + rows) / ratio;
    let queries = floats(&gpu, &dice.floats(rows * heads * width).iter().map(|v| v * 3.0).collect::<Vec<_>>());
    let [keys, values] = [(); 2].map(|_| {
        let buffer = gpu.buffer((past + rows) * key_heads * width * 2).unwrap();
        buffer.write(&dice.floats((past + rows) * key_heads * width).iter().map(|v| half::f16::from_f32(*v)).collect::<Vec<_>>());
        buffer
    });
    let selected = gpu.buffer(rows * budget * FLOAT).unwrap();
    selected.write(&(0..rows * budget).map(|i| (i % budget + i / budget % 7) as u32).collect::<Vec<_>>());
    for sparse in [false, true] {
        let parameters = [width, heads, key_heads, past, ratio, budget, blocks, 1, past + rows].map(|n| n as u32);
        let [wanted, found] = [false, true].map(|tiled| {
            let y = gpu.buffer(rows * heads * (width + 2) * FLOAT).unwrap();
            let mut buffers = vec![&queries, &keys, &values, &y];
            buffers.extend(sparse.then_some(&selected));
            let shape = Shape { sparse, ..Shape::default() };
            let mut pass = gpu.pass().unwrap();
            if tiled {
                let local = [8 * 256 * FLOAT, 8 * 256 * FLOAT, 128 * FLOAT, 8 * 8 * 64 * 2];
                pass.groups(Call { kernel: "attention_tiles", shape, buffers: &buffers, parameters: &parameters, local: &local }, [key_heads, rows, 1], 256).unwrap();
            } else {
                pass.groups(Call { kernel: "attention", shape, buffers: &buffers, parameters: &parameters, local: &[8 * width * FLOAT, 16 * FLOAT] }, [heads, rows, 1], 256).unwrap();
            }
            pass.finish().unwrap();
            y.read::<f32>(rows * heads * (width + 2)).chunks_exact(width + 2)
                .flat_map(|part| part[..width].iter().map(|v| v / part[width + 1]).chain([part[width]]).collect::<Vec<_>>()).collect::<Vec<_>>()
        });
        assert!(wanted.iter().chain(&found).all(|v| v.is_finite()));
        assert!(furthest(&wanted, &found) < 1e-3, "sparse {sparse} is off by {}", furthest(&wanted, &found));
    }
}
