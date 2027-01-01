use anyhow::{Result, ensure};

use crate::config::Vision;
use crate::draft::dense;
use crate::gpu::{Buffer, Call, Gpu, Pass, Shape};
use crate::image::order;
use crate::weights::Weights;

const FLOAT: usize = 4;
const SIMDS: usize = 8;
const STARTED_EVERY: usize = 3;

struct Plain {
    weight: Buffer,
    bias: Buffer,
    sizes: [usize; 2],
}

struct Block {
    attention_norm: [Buffer; 2],
    joined: Plain,
    out: Plain,
    inner_norm: [Buffer; 2],
    up: Plain,
    down: Plain,
}

pub struct Tower {
    vision: Vision,
    patch: Plain,
    places: Vec<f32>,
    blocks: Vec<Block>,
    last_norm: [Buffer; 2],
    merge: [Plain; 2],
}

fn run(pass: &mut Pass, kernel: &'static str, buffers: &[&Buffer], parameters: &[u32], grid: [usize; 3]) -> Result<()> {
    pass.threads(Call { kernel, shape: Shape::default(), buffers, parameters, local: &[] }, grid)
}

impl Plain {
    fn apply(&self, pass: &mut Pass, x: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
        dense(pass, &self.weight, self.sizes, x, y, rows)?;
        run(pass, "add_bias", &[&self.bias, y], &[self.sizes[1] as u32], [self.sizes[1], rows, 1])
    }
}

fn norm(pass: &mut Pass, [weight, bias]: &[Buffer; 2], x: &Buffer, y: &Buffer, width: usize, rows: usize) -> Result<()> {
    pass.groups(Call { kernel: "layer_norm", shape: Shape::default(), buffers: &[x, weight, bias, y], parameters: &[width as u32], local: &[] },
        [1, rows, 1], 32)
}

impl Tower {
    pub fn open(weights: &Weights, gpu: &Gpu, vision: &Vision) -> Result<Self> {
        let tensor = |name: &str, shape: &[usize]| {
            let entry = weights.entry(&format!("vision_tower.{name}"))?;
            ensure!(entry.dtype == "BF16" && entry.shape == shape, "vision_tower.{name} is {} {:?}, not BF16 {shape:?}", entry.dtype, entry.shape);
            gpu.tensor(weights, entry)
        };
        let plain = |name: &str, inputs: usize, outputs: usize| Ok::<_, anyhow::Error>(Plain {
            weight: tensor(&format!("{name}.weight"), &[outputs, inputs])?,
            bias: tensor(&format!("{name}.bias"), &[outputs])?,
            sizes: [inputs, outputs],
        });
        let pair = |name: &str| Ok::<_, anyhow::Error>([tensor(&format!("{name}.weight"), &[vision.hidden])?, tensor(&format!("{name}.bias"), &[vision.hidden])?]);
        let (h, wide) = (vision.hidden, vision.hidden * vision.merge * vision.merge);
        let blocks = (0..vision.layers)
            .map(|i| {
                let at = format!("blocks.{i}");
                Ok(Block {
                    attention_norm: pair(&format!("{at}.norm1"))?,
                    joined: plain(&format!("{at}.attn.qkv"), h, 3 * h)?,
                    out: plain(&format!("{at}.attn.proj"), h, h)?,
                    inner_norm: pair(&format!("{at}.norm2"))?,
                    up: plain(&format!("{at}.mlp.linear_fc1"), h, vision.inner)?,
                    down: plain(&format!("{at}.mlp.linear_fc2"), vision.inner, h)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let places = weights.floats("vision_tower.pos_embed.weight")?;
        ensure!(places.len() == vision.places * vision.places * h, "the vision tower's positions have the wrong size");
        Ok(Self {
            patch: Plain {
                weight: tensor("patch_embed.proj.weight", &[h, vision.frames, vision.patch, vision.patch, 3])?,
                bias: tensor("patch_embed.proj.bias", &[h])?,
                sizes: [vision.frames * vision.patch * vision.patch * 3, h],
            },
            places,
            blocks,
            last_norm: pair("merger.norm")?,
            merge: [plain("merger.linear_fc1", wide, wide)?, plain("merger.linear_fc2", wide, vision.out)?],
            vision: vision.clone(),
        })
    }

    fn positions(&self, rows: usize, columns: usize) -> (Vec<f32>, Vec<f32>) {
        let (side, h) = (self.vision.places, self.vision.hidden);
        let along = |at: usize, count: usize| {
            let exact = if count > 1 { at as f32 * (side - 1) as f32 / (count - 1) as f32 } else { 0.0 };
            let low = exact as usize;
            (low, (low + 1).min(side - 1), exact - low as f32)
        };
        let quarter = h / self.vision.heads / 4;
        let (mut learned, mut turns) = (Vec::with_capacity(rows * columns * h), Vec::with_capacity(rows * columns * quarter * 4));
        for (row, column) in order(rows, columns, self.vision.merge) {
            let ((top, bottom, down), (left, right, over)) = (along(row, rows), along(column, columns));
            let corner = |r: usize, c: usize| &self.places[(r * side + c) * h..(r * side + c + 1) * h];
            let corners = [corner(top, left), corner(top, right), corner(bottom, left), corner(bottom, right)];
            let shares = [(1.0 - down) * (1.0 - over), (1.0 - down) * over, down * (1.0 - over), down * over];
            learned.extend((0..h).map(|i| corners.iter().zip(shares).map(|(c, s)| c[i] * s).sum::<f32>()));
            for at in [row, column] {
                for i in 0..quarter {
                    let angle = at as f64 * 10000f64.powf(-(i as f64) / quarter as f64);
                    turns.extend([angle.cos() as f32, angle.sin() as f32]);
                }
            }
        }
        (learned, turns)
    }

    pub fn see(&self, gpu: &mut Gpu, patches: &[f32], rows: usize, columns: usize) -> Result<Vec<f32>> {
        let v = &self.vision;
        let (n, h) = (rows * columns, v.hidden);
        ensure!(patches.len() == n * self.patch.sizes[0], "the picture does not match its size");
        let width = h / v.heads;
        let (learned, turns) = self.positions(rows, columns);
        let size = |w: usize| n * w * FLOAT;
        let input = gpu.scratch("see_input", size(self.patch.sizes[0]))?;
        let added = gpu.scratch("see_places", size(h))?;
        let turn = gpu.scratch("see_turns", size(width))?;
        input.write(patches);
        added.write(&learned);
        turn.write(&turns);
        let mut pass = gpu.pass()?;
        let state = pass.gpu.scratch("see_state", size(h))?;
        let normed = pass.gpu.scratch("see_normed", size(h))?;
        let branch = pass.gpu.scratch("see_branch", size(h))?;
        let joined = pass.gpu.scratch("see_joined", size(3 * h))?;
        let queries = pass.gpu.scratch("see_queries", size(h))?;
        let keys = pass.gpu.scratch("see_keys", size(h) / 2)?;
        let values = pass.gpu.scratch("see_values", size(h) / 2)?;
        let parts = pass.gpu.scratch("see_parts", n * v.heads * (width + 2) * FLOAT)?;
        let seen = pass.gpu.scratch("see_seen", size(h))?;
        let inner = pass.gpu.scratch("see_inner", size(v.inner))?;
        self.patch.apply(&mut pass, &input, &state, n)?;
        run(&mut pass, "add_floats", &[&added, &state], &[], [n * h, 1, 1])?;
        for (i, block) in self.blocks.iter().enumerate() {
            norm(&mut pass, &block.attention_norm, &state, &normed, h, n)?;
            block.joined.apply(&mut pass, &normed, &joined, n)?;
            run(&mut pass, "turn_patches", &[&joined, &turn, &queries, &keys, &values], &[width as u32, v.heads as u32], [v.heads, n, 1])?;
            let parameters = [width, v.heads, v.heads, n, 1, 0, 0, 1, n].map(|p| p as u32);
            pass.groups(
                Call {
                    kernel: "attention",
                    shape: Shape { whole: true, ..Shape::default() },
                    buffers: &[&queries, &keys, &values, &parts],
                    parameters: &parameters,
                    local: &[SIMDS * width * FLOAT, 2 * SIMDS * FLOAT],
                },
                [v.heads, n, 1], 32 * SIMDS)?;
            pass.threads(
                Call { kernel: "join_attention", shape: Shape { plain: true, ..Shape::default() }, buffers: &[&parts, &seen],
                    parameters: &[width as u32, v.heads as u32, 1], local: &[] },
                [h, n, 1])?;
            block.out.apply(&mut pass, &seen, &branch, n)?;
            run(&mut pass, "add_floats", &[&branch, &state], &[], [n * h, 1, 1])?;
            norm(&mut pass, &block.inner_norm, &state, &normed, h, n)?;
            block.up.apply(&mut pass, &normed, &inner, n)?;
            run(&mut pass, "gelu", &[&inner], &[1], [n * v.inner, 1, 1])?;
            block.down.apply(&mut pass, &inner, &branch, n)?;
            run(&mut pass, "add_floats", &[&branch, &state], &[], [n * h, 1, 1])?;
            if i % STARTED_EVERY == 0 {
                pass.start()?;
            }
        }
        let merged = n / (v.merge * v.merge);
        let wide = self.merge[0].sizes[1];
        let mixed = pass.gpu.scratch("see_mixed", merged * wide * FLOAT)?;
        let out = pass.gpu.scratch("see_out", merged * v.out * FLOAT)?;
        norm(&mut pass, &self.last_norm, &state, &normed, h, n)?;
        self.merge[0].apply(&mut pass, &normed, &mixed, merged)?;
        run(&mut pass, "gelu", &[&mixed], &[0], [merged * wide, 1, 1])?;
        self.merge[1].apply(&mut pass, &mixed, &out, merged)?;
        pass.finish()?;
        Ok(out.read(merged * v.out))
    }
}
