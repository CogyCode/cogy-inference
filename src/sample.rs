use std::hash::{BuildHasher, RandomState};

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: Option<u64>,
}

const SCANNED: usize = 256;

pub struct Sampler {
    sampling: Sampling,
    state: u64,
}

impl Sampler {
    pub fn new(sampling: Sampling) -> Self {
        let state = sampling.seed.unwrap_or_else(|| RandomState::new().hash_one(0));
        Self { sampling, state }
    }

    fn draw(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        let higher = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
        if self.sampling.temperature == 0.0 {
            return (0..logits.len() as u32).min_by(higher).expect("there is a vocabulary");
        }
        let most = if self.sampling.top_k > 0 { self.sampling.top_k.min(logits.len()) } else { logits.len() };
        if most > SCANNED {
            let mut order: Vec<u32> = (0..logits.len() as u32).collect();
            order.sort_by(higher);
            order.truncate(most);
            return self.draw_from(logits, order);
        }
        let mut order: Vec<u32> = (0..most as u32).collect();
        order.sort_by(higher);
        for (token, value) in logits.iter().enumerate().skip(most) {
            if *value > logits[order[most - 1] as usize] {
                order.pop();
                order.insert(order.partition_point(|t| logits[*t as usize] >= *value), token as u32);
            }
        }
        self.draw_from(logits, order)
    }

    fn draw_from(&mut self, logits: &[f32], order: Vec<u32>) -> u32 {
        let top = logits[order[0] as usize];
        let mut weights: Vec<f32> = order.iter().map(|t| ((logits[*t as usize] - top) / self.sampling.temperature).exp()).collect();
        let total: f32 = weights.iter().sum();
        let mut reached = 0.0;
        let kept = weights.iter().position(|w| { reached += w / total; reached >= self.sampling.top_p }).map_or(weights.len(), |i| i + 1);
        weights.truncate(kept);
        let mut left = self.draw() * weights.iter().sum::<f32>();
        for (token, weight) in order.iter().zip(&weights) {
            left -= weight;
            if left < 0.0 {
                return *token;
            }
        }
        order[kept - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(temperature: f32, top_p: f32, top_k: usize) -> Sampler {
        Sampler::new(Sampling { temperature, top_p, top_k, seed: Some(3) })
    }

    #[test]
    fn zero_temperature_takes_the_highest() {
        assert_eq!(sampler(0.0, 1.0, 0).pick(&[0.1, 3.0, 2.9]), 1);
    }

    #[test]
    fn top_k_and_top_p_bound_the_choice() {
        let logits = [2.0, 1.9, 1.8, -1.0];
        let mut by_k = sampler(1.0, 1.0, 2);
        let mut by_p = sampler(1.0, 0.3, 0);
        for _ in 0..200 {
            assert!(by_k.pick(&logits) < 2);
            assert_eq!(by_p.pick(&logits), 0);
        }
    }

    #[test]
    fn a_wide_top_k_picks_from_the_same_tokens() {
        let logits: Vec<f32> = (0..5000).map(|i| ((i * 7919) % 5000) as f32 / 500.0).collect();
        let mut best: Vec<u32> = (0..5000).collect();
        best.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        for most in [256, 257, 1000] {
            let mut by_k = sampler(2.0, 1.0, most);
            assert!((0..300).all(|_| best[..most].contains(&by_k.pick(&logits))));
        }
    }

    #[test]
    fn draws_follow_the_weights() {
        let logits = [0.75f32.ln(), 0.25f32.ln()];
        let mut sampler = sampler(1.0, 1.0, 0);
        let first = (0..4000).filter(|_| sampler.pick(&logits) == 0).count();
        assert!((2850..3150).contains(&first), "{first}");
    }
}
