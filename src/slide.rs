//! 滑动验证码背景还原与缺口定位（纯 Rust 确定性实现，WASM 与 native 通用）。
//!
//! gt 将滑动背景切成 52 片乱序下发。还原为 260×160 后逐列比较带缺口背景与完整背景，
//! 即得缺口水平位置。拖动轨迹的生成不在本模块内，由调用方实现。

use anyhow::{bail, Context, Result};
use image::{GenericImageView, RgbImage};

/// 切片在原图中的排列顺序：索引为还原后位置，值为其在乱序图中的位置。
const OFFSETS: [u32; 52] = [
    39, 38, 48, 49, 41, 40, 46, 47, 35, 34, 50, 51, 33, 32, 28, 29, 27, 26, 36, 37, 31, 30, 44, 45,
    43, 42, 12, 13, 23, 22, 14, 15, 21, 20, 8, 9, 25, 24, 6, 7, 3, 2, 0, 1, 11, 10, 4, 5, 19, 18,
    16, 17,
];

const SLICE_WIDTH: u32 = 10;
const SLICE_HEIGHT: u32 = 80;
const SOURCE_STRIDE: u32 = 12;
pub const RESTORED_WIDTH: u32 = 260;
pub const RESTORED_HEIGHT: u32 = 160;
const MIN_SOURCE_WIDTH: u32 = 310;
/// 单像素三通道绝对差之和低于该值视为噪声，不计入缺口判定。
const NOISE_FLOOR: u32 = 50;
/// 缺口不会出现在最左或最右边缘区域。
const EDGE_MARGIN: u32 = 40;

/// 把乱序切片图像（PNG/JPEG 字节）重排为 260×160 完整背景。
pub fn restore_background(data: &[u8]) -> Result<RgbImage> {
    let img = image::load_from_memory(data).context("cannot decode background image")?;
    let (width, height) = img.dimensions();
    if width < MIN_SOURCE_WIDTH || height < RESTORED_HEIGHT {
        bail!("background too small: {width}x{height} (need at least 310x160)");
    }

    let rgb = img.to_rgb8();
    let src_raw = rgb.as_raw();
    let src_stride_bytes = width as usize * 3;
    let dst_stride_bytes = RESTORED_WIDTH as usize * 3;
    let slice_row_bytes = SLICE_WIDTH as usize * 3;

    let mut dst_raw = vec![0u8; RESTORED_HEIGHT as usize * dst_stride_bytes];
    for (index, &offset) in OFFSETS.iter().enumerate() {
        let index = index as u32;
        let src_x = (offset % 26) * SOURCE_STRIDE;
        let src_y = if offset > 25 { SLICE_HEIGHT } else { 0 };
        let dst_x = (index % 26) * SLICE_WIDTH;
        let dst_y = if index > 25 { SLICE_HEIGHT } else { 0 };

        for row in 0..SLICE_HEIGHT {
            let sy = (src_y + row) as usize;
            let dy = (dst_y + row) as usize;
            let src_start = sy * src_stride_bytes + src_x as usize * 3;
            let dst_start = dy * dst_stride_bytes + dst_x as usize * 3;
            dst_raw[dst_start..dst_start + slice_row_bytes]
                .copy_from_slice(&src_raw[src_start..src_start + slice_row_bytes]);
        }
    }

    RgbImage::from_raw(RESTORED_WIDTH, RESTORED_HEIGHT, dst_raw)
        .context("failed to build restored RGB image")
}

/// 在已还原的带缺口背景与完整背景之间定位缺口水平位置（像素）。
///
/// 图像无差异或尺寸不足时返回 0；并列峰值取最左侧列。
pub fn find_gap_in_images(bg: &RgbImage, fullbg: &RgbImage) -> u32 {
    let width = bg.width().min(fullbg.width());
    let height = bg.height().min(fullbg.height());
    if width <= 2 * EDGE_MARGIN || height == 0 {
        return 0;
    }

    let bg_stride = bg.width() as usize * 3;
    let full_stride = fullbg.width() as usize * 3;
    let bg_raw = bg.as_raw();
    let full_raw = fullbg.as_raw();

    let mut per_column = vec![0u64; width as usize];
    for y in 0..height as usize {
        let b_row = &bg_raw[y * bg_stride..y * bg_stride + width as usize * 3];
        let f_row = &full_raw[y * full_stride..y * full_stride + width as usize * 3];
        for (col_acc, (&[br, bg_g, bb], &[fr, fg, fb])) in per_column.iter_mut().zip(
            b_row
                .as_chunks::<3>()
                .0
                .iter()
                .zip(f_row.as_chunks::<3>().0.iter()),
        ) {
            let diff = br.abs_diff(fr) as u32 + bg_g.abs_diff(fg) as u32 + bb.abs_diff(fb) as u32;
            if diff > NOISE_FLOOR {
                *col_acc += diff as u64;
            }
        }
    }

    let start = EDGE_MARGIN as usize;
    let end = (width - EDGE_MARGIN) as usize;
    let mut peak = 0u64;
    let mut peak_x = 0u32;
    for (offset, &val) in per_column[start..end].iter().enumerate() {
        if val > peak {
            peak = val;
            peak_x = (start + offset) as u32;
        }
    }
    peak_x
}

/// 由带缺口背景与完整背景（原始 PNG/JPEG 字节）还原并定位滑动缺口距离。
pub fn find_gap(bg: &[u8], fullbg: &[u8]) -> Result<u32> {
    let restored_bg = restore_background(bg)?;
    let restored_fullbg = restore_background(fullbg)?;
    Ok(find_gap_in_images(&restored_bg, &restored_fullbg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb};
    use std::io::Cursor;

    fn encode_png(img: &RgbImage) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn restore_produces_expected_canvas_and_slice_mapping() {
        let mut src = RgbImage::new(312, 160);
        for x in 0..312 {
            for y in 0..160 {
                src.put_pixel(x, y, Rgb([(x % 256) as u8, (y % 256) as u8, 0]));
            }
        }
        let restored = restore_background(&encode_png(&src)).unwrap();
        assert_eq!(restored.dimensions(), (260, 160));
        // index 0 对应 offset=39 -> src_x=(39%26)*12=156, src_y=80
        assert_eq!(*restored.get_pixel(0, 0), Rgb([156, 80, 0]));
    }

    #[test]
    fn restore_rejects_undersized_and_corrupt_inputs() {
        let small = RgbImage::new(300, 160);
        assert!(restore_background(&encode_png(&small)).is_err());
        assert!(restore_background(b"not an image").is_err());
    }

    #[test]
    fn finds_synthetic_gap_and_returns_zero_when_identical() {
        let full = RgbImage::from_pixel(260, 160, Rgb([200, 200, 200]));
        assert_eq!(find_gap_in_images(&full, &full), 0);

        let mut bg = full.clone();
        for x in 130..138 {
            for y in 0..160 {
                bg.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        // 并列峰值取最左侧列 130
        assert_eq!(find_gap_in_images(&bg, &full), 130);
    }

    #[test]
    fn find_gap_end_to_end_on_scrambled_pngs() {
        let full = RgbImage::from_pixel(312, 160, Rgb([200, 200, 200]));
        let mut bg = full.clone();
        // 目标还原列 x=130 位于 index=13（target_x=130..140, target_y=0..80），对应 OFFSETS[13]=32 -> (6*12=72, 80)
        let off = OFFSETS[13];
        let sx = (off % 26) * SOURCE_STRIDE;
        let sy = if off > 25 { SLICE_HEIGHT } else { 0 };
        for dx in 0..8 {
            for dy in 0..SLICE_HEIGHT {
                bg.put_pixel(sx + dx, sy + dy, Rgb([10, 10, 10]));
            }
        }
        let dist = find_gap(&encode_png(&bg), &encode_png(&full)).unwrap();
        assert_eq!(dist, 130);
    }
}
