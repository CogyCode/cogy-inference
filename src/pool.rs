use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};

use crate::gpu::{Buffer, Gpu};
use crate::weights::{Entry, Weights};

const EMPTY: u32 = u32::MAX;
const READERS: usize = 8;
const HALF_LIFE: f32 = 256.0;

pub struct Part {
    pub buffer: Buffer,
    bytes: usize,
    layers: Vec<Entry>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Traffic {
    pub kept: u64,
    pub read: u64,
    pub streamed: u64,
}

pub struct Pool {
    experts: usize,
    parts: Vec<Part>,
    slot_of: Vec<u32>,
    owner: Vec<u32>,
    heat: Vec<f32>,
    seen: Vec<u32>,
    clock: u32,
    pub traffic: Traffic,
}

struct Read {
    file: usize,
    from: u64,
    to: *mut u8,
    bytes: usize,
}

unsafe impl Sync for Read {}

impl Pool {
    pub fn open(gpu: &Gpu, experts: usize, tensors: Vec<Vec<Entry>>, budget: usize) -> Result<Self> {
        let layers = tensors.first().map_or(0, Vec::len);
        let mut sizes = Vec::new();
        for part in &tensors {
            let first = part.first().context("the model has no experts")?;
            ensure!(part.len() == layers && part.iter().all(|e| e.shape == first.shape && e.dtype == first.dtype),
                "experts are packed differently from layer to layer, so they cannot be paged");
            sizes.push(first.bytes / experts);
        }
        let each: usize = sizes.iter().sum();
        let slots = (budget / each).min(layers * experts);
        ensure!(slots >= experts, "expert memory must be at least {:.2} GB for this model", (each * experts) as f64 / 1e9);
        let parts = tensors.into_iter().zip(sizes)
            .map(|(layers, bytes)| Ok(Part { buffer: gpu.buffer(slots * bytes)?, bytes, layers }))
            .collect::<Result<Vec<_>>>()?;
        let all = layers * experts;
        Ok(Self {
            experts,
            parts,
            slot_of: vec![EMPTY; all],
            owner: vec![EMPTY; slots],
            heat: vec![0.0; all],
            seen: vec![0; all],
            clock: 0,
            traffic: Traffic::default(),
        })
    }

    pub fn slots(&self) -> usize {
        self.owner.len()
    }

    pub fn part(&self, index: usize) -> &Buffer {
        &self.parts[index].buffer
    }

    fn warmth(&self, expert: usize) -> f32 {
        self.heat[expert] * (-((self.clock - self.seen[expert]) as f32) / HALF_LIFE).exp2()
    }

    pub fn prepare(&mut self, weights: &Weights, usage: &[u64]) -> Result<usize> {
        ensure!(usage.len() == self.heat.len(), "the expert profile is for a different model");
        let most = usage.iter().copied().max().unwrap_or(0);
        if most == 0 {
            return Ok(0);
        }
        self.clock += 1;
        for (id, uses) in usage.iter().enumerate() {
            self.heat[id] = *uses as f32 / most as f32 * HALF_LIFE;
            self.seen[id] = self.clock;
        }
        let mut order: Vec<usize> = (0..usage.len()).filter(|id| usage[*id] > 0).collect();
        order.sort_by_key(|id| (std::cmp::Reverse(usage[*id]), *id));
        order.truncate(self.owner.len() - self.experts);
        let mut wanted = vec![false; usage.len()];
        order.iter().for_each(|id| wanted[*id] = true);
        let mut free: Vec<usize> = (self.experts..self.owner.len())
            .filter(|slot| self.owner[*slot] == EMPTY || !wanted[self.owner[*slot] as usize])
            .collect();
        order.retain(|id| self.slot_of[*id] == EMPTY || (self.slot_of[*id] as usize) < self.experts);
        order.sort_unstable();
        let mut loaded = 0;
        for same in order.chunk_by(|a, b| a / self.experts == b / self.experts) {
            let slots = free.split_off(free.len() - same.len());
            for slot in &slots {
                let old = std::mem::replace(&mut self.owner[*slot], EMPTY);
                if old != EMPTY {
                    self.slot_of[old as usize] = EMPTY;
                }
            }
            self.fill(weights, same[0] / self.experts, same, &slots)?;
            for (id, slot) in same.iter().zip(&slots) {
                self.owner[*slot] = *id as u32;
                let old = std::mem::replace(&mut self.slot_of[*id], *slot as u32);
                if old != EMPTY {
                    self.owner[old as usize] = EMPTY;
                }
            }
            loaded += same.len();
        }
        Ok(loaded)
    }

    pub fn admit(&mut self, weights: &Weights, layer: usize, chosen: &[u32], bulk: bool) -> Result<Vec<u32>> {
        if layer == 0 && !bulk {
            self.clock += 1;
        }
        let first = layer * self.experts;
        let mut wanted = vec![0u32; self.experts];
        chosen.iter().for_each(|e| wanted[*e as usize] += 1);
        let mut missing = Vec::new();
        for (expert, uses) in wanted.iter().enumerate().filter(|(_, uses)| **uses > 0) {
            let id = first + expert;
            if !bulk {
                self.heat[id] = self.warmth(id) + *uses as f32;
                self.seen[id] = self.clock;
            }
            match self.slot_of[id] {
                EMPTY => missing.push(id),
                _ => self.traffic.kept += u64::from(!bulk),
            }
        }
        if !missing.is_empty() {
            *(if bulk { &mut self.traffic.streamed } else { &mut self.traffic.read }) += missing.len() as u64;
            let slots = self.free(missing.len(), first, &wanted, bulk)?;
            let filled = self.fill(weights, layer, &missing, &slots);
            for (id, slot) in missing.iter().zip(&slots) {
                let old = std::mem::replace(&mut self.owner[*slot], if filled.is_ok() { *id as u32 } else { EMPTY });
                if old != EMPTY {
                    self.slot_of[old as usize] = EMPTY;
                }
                if filled.is_ok() {
                    self.slot_of[*id] = *slot as u32;
                }
            }
            filled?;
        }
        Ok(chosen.iter().map(|e| self.slot_of[first + *e as usize]).collect())
    }

    fn free(&self, count: usize, first: usize, wanted: &[u32], bulk: bool) -> Result<Vec<usize>> {
        let in_use = |owner: u32| (owner as usize).checked_sub(first).and_then(|e| wanted.get(e)).is_some_and(|uses| *uses > 0);
        let mut slots: Vec<(f32, usize)> = self.owner.iter().enumerate()
            .filter(|(_, owner)| **owner == EMPTY || !in_use(**owner))
            .map(|(slot, owner)| (if *owner == EMPTY { -1.0 } else { self.warmth(*owner as usize) }, slot))
            .collect();
        ensure!(slots.len() >= count, "expert memory is too small for one layer");
        if bulk {
            slots.sort_unstable_by_key(|(_, slot)| (self.owner[*slot] != EMPTY, *slot));
            slots.truncate(count);
        }
        if slots.len() > count {
            slots.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0));
        }
        Ok(slots[..count].iter().map(|(_, slot)| *slot).collect())
    }

    fn fill(&self, weights: &Weights, layer: usize, missing: &[usize], slots: &[usize]) -> Result<()> {
        let mut reads = Vec::with_capacity(missing.len() * self.parts.len());
        for (id, slot) in missing.iter().zip(slots) {
            for part in &self.parts {
                let entry = &part.layers[layer];
                reads.push(Read {
                    file: entry.file,
                    from: (entry.offset + (id % self.experts) * part.bytes) as u64,
                    to: part.buffer.pointer(slot * part.bytes, part.bytes),
                    bytes: part.bytes,
                });
            }
        }
        let next = AtomicUsize::new(0);
        let work = || -> std::io::Result<()> {
            while let Some(read) = reads.get(next.fetch_add(1, Ordering::Relaxed)) {
                let to = unsafe { std::slice::from_raw_parts_mut(read.to, read.bytes) };
                weights.file(read.file).read_exact_at(to, read.from)?;
            }
            Ok(())
        };
        std::thread::scope(|scope| {
            let helpers: Vec<_> = (1..READERS.min(reads.len())).map(|_| scope.spawn(work)).collect();
            let mine = work();
            helpers.into_iter().map(|h| h.join().expect("a reader never panics")).fold(mine, std::io::Result::and)
        })
        .context("an expert cannot be read from the SSD")
    }
}
