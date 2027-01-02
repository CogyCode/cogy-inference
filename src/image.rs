use std::ffi::c_void;

use anyhow::{Context, Result, ensure};
use base64::Engine as _;
use image::imageops::FilterType;

use crate::config::Vision;

const LONGEST_SIDE: u32 = 16384;

pub struct Picture {
    pub patches: Vec<f32>,
    pub rows: usize,
    pub columns: usize,
    pub key: u64,
}

pub fn decode(url: &str) -> Result<Vec<u8>> {
    let data = url.strip_prefix("data:").context("an image is sent as a data: URL, not as a link")?;
    let (kind, body) = data.split_once(',').context("the image's data: URL has no data")?;
    ensure!(kind.starts_with("image/") && kind.ends_with(";base64"), "the image's data: URL is not a base64 image");
    base64::engine::general_purpose::STANDARD.decode(body.trim()).context("the image's base64 cannot be read")
}

pub fn fit(height: usize, width: usize, unit: usize, least: usize, most: usize) -> Result<(usize, usize)> {
    ensure!(height.max(width) <= 200 * height.min(width), "the image is more than 200 times longer than it is wide");
    let near = |side: usize| ((side as f64 / unit as f64).round_ties_even() as usize * unit).max(unit);
    let (high, wide) = (near(height), near(width));
    let area = (height * width) as f64;
    if high * wide > most {
        let shrink = (area / most as f64).sqrt();
        let down = |side: usize| ((side as f64 / shrink / unit as f64).floor() as usize * unit).max(unit);
        return Ok((down(height), down(width)));
    }
    if high * wide < least {
        let grow = (least as f64 / area).sqrt();
        let up = |side: usize| (side as f64 * grow / unit as f64).ceil() as usize * unit;
        return Ok((up(height), up(width)));
    }
    Ok((high, wide))
}

unsafe extern "C" {
    fn CC_SHA256(data: *const c_void, length: u32, digest: *mut u8) -> *mut u8;
}

fn fingerprint(bytes: &[u8]) -> Result<u64> {
    let length = u32::try_from(bytes.len()).context("the image is too large")?;
    let mut digest = [0u8; 32];
    unsafe { CC_SHA256(bytes.as_ptr().cast(), length, digest.as_mut_ptr()) };
    Ok(u64::from_le_bytes(digest[..8].try_into()?))
}

impl Picture {
    pub fn read(bytes: &[u8], vision: &Vision) -> Result<Self> {
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(LONGEST_SIDE);
        limits.max_image_height = Some(LONGEST_SIDE);
        reader.limits(limits);
        let picture = reader.decode().context("the image cannot be read")?.to_rgb8();
        let unit = vision.patch * vision.merge;
        let (high, wide) = fit(picture.height() as usize, picture.width() as usize, unit, vision.least, vision.most)?;
        let picture = image::imageops::resize(&picture, wide as u32, high as u32, FilterType::CatmullRom);
        let (rows, columns) = (high / vision.patch, wide / vision.patch);
        let mut patches = Vec::with_capacity(high * wide * 3 * vision.frames);
        for (row, column) in order(rows, columns, vision.merge) {
            for _ in 0..vision.frames {
                for y in 0..vision.patch {
                    for x in 0..vision.patch {
                        let pixel = picture.get_pixel((column * vision.patch + x) as u32, (row * vision.patch + y) as u32);
                        patches.extend(pixel.0.map(|v| v as f32 / 127.5 - 1.0));
                    }
                }
            }
        }
        Ok(Self { patches, rows, columns, key: fingerprint(bytes)? })
    }
}

pub fn order(rows: usize, columns: usize, merge: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows / merge).flat_map(move |r| {
        (0..columns / merge).flat_map(move |c| (0..merge).flat_map(move |y| (0..merge).map(move |x| (r * merge + y, c * merge + x))))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_the_limits() {
        assert_eq!(fit(480, 640, 32, 65536, 1 << 20).unwrap(), (480, 640));
        assert_eq!(fit(100, 100, 32, 65536, 1 << 20).unwrap(), (256, 256));
        let (high, wide) = fit(3000, 4000, 32, 65536, 1 << 20).unwrap();
        assert!(high * wide <= 1 << 20 && high % 32 == 0 && wide % 32 == 0);
        assert!(fit(1, 500, 32, 65536, 1 << 20).is_err());
    }

    #[test]
    fn patches_go_by_merged_block() {
        assert_eq!(order(2, 4, 2).collect::<Vec<_>>(), [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
    }

    #[test]
    fn a_picture_keeps_its_fingerprint() {
        assert_eq!(fingerprint(b"abc").unwrap().to_le_bytes(), [0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea]);
        assert_ne!(fingerprint(b"abd").unwrap(), fingerprint(b"abc").unwrap());
    }

    #[test]
    fn links_are_refused() {
        assert!(decode("https://example.com/a.png").unwrap_err().to_string().contains("data: URL"));
    }
}
