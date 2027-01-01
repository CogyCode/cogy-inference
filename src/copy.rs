use std::collections::HashMap;

const SEED: usize = 4;
const SURE: usize = 12;

#[derive(Default)]
pub struct Copier {
    seen: HashMap<[u32; SEED], usize>,
    read: usize,
}

impl Copier {
    pub fn clear(&mut self) {
        self.seen.clear();
        self.read = 0;
    }

    pub fn guess(&mut self, tokens: &[u32], anchor: u32, most: usize) -> Vec<u32> {
        if tokens.len() < self.read {
            self.clear();
        }
        while self.read + SEED < tokens.len() {
            let seed = tokens[self.read..self.read + SEED].try_into().expect("a seed has a fixed length");
            self.seen.insert(seed, self.read + SEED);
            self.read += 1;
        }
        let Some(before) = tokens.len().checked_sub(SEED - 1) else { return Vec::new() };
        let mut seed = [anchor; SEED];
        seed[..SEED - 1].copy_from_slice(&tokens[before..]);
        let Some(&from) = self.seen.get(&seed) else { return Vec::new() };
        let matched = SEED + tokens[..before].iter().rev().zip(tokens[..from - SEED].iter().rev()).take_while(|(a, b)| a == b).count();
        let length = if matched >= SURE { most } else { most.min(matched) };
        tokens[from..tokens.len().min(from + length)].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeat_is_continued() {
        let mut tokens: Vec<u32> = (0..40).collect();
        tokens.extend(3..20);
        assert_eq!(Copier::default().guess(&tokens, 20, 8), [21, 22, 23, 24, 25, 26, 27, 28]);
    }

    #[test]
    fn a_short_match_is_trusted_less() {
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 90, 91, 2, 3, 4];
        assert_eq!(Copier::default().guess(&tokens, 5, 31), [6, 7, 8, 9]);
    }

    #[test]
    fn the_latest_repeat_wins() {
        let tokens = [1, 2, 3, 4, 50, 50, 50, 50, 1, 2, 3, 4, 60, 60, 60, 60, 1, 2, 3];
        assert_eq!(Copier::default().guess(&tokens, 4, 2), [60, 60]);
    }

    #[test]
    fn new_text_gives_nothing_and_shrinking_is_safe() {
        let mut copier = Copier::default();
        let tokens: Vec<u32> = (0..50).collect();
        assert!(copier.guess(&tokens, 99, 8).is_empty());
        assert!(copier.guess(&tokens[..2], 2, 8).is_empty());
        assert!(copier.guess(&tokens[..9], 9, 8).is_empty());
    }
}
