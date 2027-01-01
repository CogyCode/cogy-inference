use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const FADE: f64 = 0.8;

pub struct Profiles {
    folder: PathBuf,
}

pub fn check(name: &str) -> Result<()> {
    let plain = name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
    ensure!(!name.is_empty() && name.len() <= 64 && plain, "an expert profile is named with a-z, 0-9 and -");
    Ok(())
}

impl Profiles {
    pub fn open(folder: &Path) -> Result<Self> {
        std::fs::create_dir_all(folder).with_context(|| format!("{} cannot be made", folder.display()))?;
        Ok(Self { folder: folder.into() })
    }

    fn path(&self, name: &str) -> Result<PathBuf> {
        check(name)?;
        Ok(self.folder.join(format!("{name}.json")))
    }

    pub fn read(&self, name: &str, experts: usize) -> Result<Option<Vec<u64>>> {
        let path = self.path(name)?;
        if !path.is_file() {
            return Ok(None);
        }
        let said: Value = serde_json::from_str(&std::fs::read_to_string(&path)?).with_context(|| format!("{} cannot be read", path.display()))?;
        let uses: Vec<u64> = serde_json::from_value(said["uses"].clone()).with_context(|| format!("{} has no uses", path.display()))?;
        ensure!(uses.len() == experts, "{} is for a different model", path.display());
        Ok(Some(uses))
    }

    pub fn learn(&self, name: &str, uses: &[u64]) -> Result<()> {
        let path = self.path(name)?;
        let before = self.read(name, uses.len())?.unwrap_or_else(|| vec![0; uses.len()]);
        let uses: Vec<u64> = before.iter().zip(uses).map(|(old, new)| (*old as f64 * FADE) as u64 + new).collect();
        let partial = path.with_extension("partial");
        std::fs::write(&partial, json!({"uses": uses}).to_string())?;
        std::fs::rename(partial, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_adds_up_and_old_use_fades() {
        let folder = std::env::temp_dir().join(format!("cogy-profiles-{}", std::process::id()));
        let profiles = Profiles::open(&folder).unwrap();
        assert!(profiles.read("coding", 3).unwrap().is_none());
        profiles.learn("coding", &[10, 0, 5]).unwrap();
        profiles.learn("coding", &[0, 4, 5]).unwrap();
        assert_eq!(profiles.read("coding", 3).unwrap().unwrap(), [8, 4, 9]);
        assert!(profiles.read("coding", 4).is_err());
        assert!(profiles.read("../x", 3).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
