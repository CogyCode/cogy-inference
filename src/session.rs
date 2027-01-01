use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::gpu::Buffer;

const SHORTEST: usize = 256;
const ABANDONED: Duration = Duration::from_secs(3600);

pub struct Mark {
    pub at: usize,
    pub parts: Vec<Vec<u8>>,
}

pub struct Shelf {
    folder: PathBuf,
    space: u64,
    model: String,
}

pub struct Stored {
    path: PathBuf,
    pub tokens: Vec<u32>,
    start: u64,
}

pub fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

fn header(path: &Path) -> Result<(Value, u64)> {
    let mut file = File::open(path)?;
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    ensure!(length <= file.metadata()?.len(), "{} is cut short", path.display());
    let mut text = vec![0; length as usize];
    file.read_exact(&mut text)?;
    Ok((serde_json::from_slice(&text)?, 8 + length))
}

impl Shelf {
    pub fn open(folder: &Path, space: u64, model: String) -> Result<Self> {
        DirBuilder::new().recursive(true).mode(0o700).create(folder).with_context(|| format!("{} cannot be made", folder.display()))?;
        for entry in std::fs::read_dir(folder)? {
            let entry = entry?;
            let old = entry.metadata()?.modified()?.elapsed().is_ok_and(|age| age > ABANDONED);
            if old && entry.path().extension().is_some_and(|e| e == "partial") {
                std::fs::remove_file(entry.path())?;
            }
        }
        Ok(Self { folder: folder.into(), space, model })
    }

    fn files(&self) -> Result<Vec<(SystemTime, u64, PathBuf)>> {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(&self.folder)? {
            let entry = entry?;
            if entry.path().extension().is_some_and(|e| e == "session") {
                let about = entry.metadata()?;
                found.push((about.modified()?, about.len(), entry.path()));
            }
        }
        found.sort();
        Ok(found)
    }

    pub fn save(&self, tokens: &[u32], mark: &Mark, grown: &[(Buffer, usize)]) -> Result<()> {
        if mark.at < SHORTEST {
            return Ok(());
        }
        let size: usize = mark.parts.iter().map(Vec::len).sum::<usize>() + grown.iter().map(|(_, each)| each * mark.at).sum::<usize>();
        if size as u64 > self.space {
            return Ok(());
        }
        let tokens = &tokens[..mark.at];
        let mut replaced = Vec::new();
        for (_, length, path) in self.files()? {
            let (said, _) = header(&path)?;
            let held: Vec<u32> = serde_json::from_value(said["tokens"].clone())?;
            if said["model"] == self.model.as_str() && tokens.starts_with(&held) {
                if held.len() == tokens.len() {
                    return Ok(());
                }
                replaced.push((length, path));
            }
        }
        let mut used: u64 = self.files()?.iter().map(|(_, size, _)| size).sum::<u64>() - replaced.iter().map(|(length, _)| length).sum::<u64>();
        for (_, length, path) in self.files()?.into_iter().filter(|(_, _, path)| replaced.iter().all(|(_, old)| old != path)) {
            if used + size as u64 <= self.space {
                break;
            }
            std::fs::remove_file(path)?;
            used -= length;
        }
        let name = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_nanos();
        let partial = self.folder.join(format!("{name}.partial"));
        let text = json!({"model": self.model, "tokens": tokens}).to_string().into_bytes();
        let mut file = BufWriter::new(OpenOptions::new().write(true).create_new(true).mode(0o600).open(&partial)?);
        file.write_all(&(text.len() as u64).to_le_bytes())?;
        file.write_all(&text)?;
        for part in &mark.parts {
            file.write_all(part)?;
        }
        for (buffer, each) in grown {
            file.write_all(buffer.bytes(each * mark.at))?;
        }
        file.into_inner()?;
        std::fs::rename(&partial, self.folder.join(format!("{name}.session")))?;
        for (_, path) in replaced {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    pub fn find(&self, prompt: &[u32], beyond: usize) -> Result<Option<Stored>> {
        let mut best: Option<Stored> = None;
        for (_, _, path) in self.files()? {
            let (said, start) = header(&path)?;
            if said["model"] != self.model.as_str() {
                continue;
            }
            let tokens: Vec<u32> = serde_json::from_value(said["tokens"].clone())?;
            let longest = best.as_ref().map_or(beyond, |b| b.tokens.len());
            if tokens.len() > longest && tokens.len() < prompt.len() && prompt.starts_with(&tokens) {
                best = Some(Stored { path, tokens, start });
            }
        }
        Ok(best)
    }
}

impl Stored {
    pub fn load(&self, sizes: &[usize], grown: &[(Buffer, usize)]) -> Result<Mark> {
        use std::io::{Seek, SeekFrom};
        let mut file = File::open(&self.path)?;
        file.set_modified(SystemTime::now()).ok();
        file.seek(SeekFrom::Start(self.start))?;
        let at = self.tokens.len();
        let wanted = self.start as usize + sizes.iter().sum::<usize>() + grown.iter().map(|(_, each)| each * at).sum::<usize>();
        ensure!(file.metadata()?.len() as usize == wanted, "{} does not fit this model", self.path.display());
        let mut parts = Vec::with_capacity(sizes.len());
        for size in sizes {
            let mut part = vec![0; *size];
            file.read_exact(&mut part)?;
            parts.push(part);
        }
        for (buffer, each) in grown {
            let to = unsafe { std::slice::from_raw_parts_mut(buffer.pointer(0, each * at), each * at) };
            file.read_exact(to)?;
        }
        Ok(Mark { at, parts })
    }
}
