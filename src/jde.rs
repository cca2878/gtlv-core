//! 单路 YOLO26-JDE 联合检测与特征提取：
//! letterbox 预处理 → 单次推理输出检测框 + stride-4 特征图 → NMS → 3×3 RoIAlign + L2 归一化。

use anyhow::{bail, Result};
use std::io::Cursor;
use std::sync::Arc;
use tract_nnef::prelude::*;
use tract_nnef::tract_core::floats::FloatPrecisionTranslator;
use tract_nnef::tract_core::model::translator::Translate;

/// JDE 检测头输出的原始检测框（原图像素坐标）。对外的聚合形态见 [`crate::types::Detection`]。
#[derive(Debug, Clone)]
pub struct RawDetection {
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
    pub confidence: f32,
    pub class_id: i32,
}

/// Letterbox 几何参数：原图与模型输入空间（默认 384×384）之间的双向仿射映射。
#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub orig_w: f32,
    pub orig_h: f32,
}

impl Letterbox {
    /// 把 letterbox 空间的坐标反算回原图像素坐标，并钳制在图内。
    pub fn to_original(&self, x: f32, y: f32) -> (f32, f32) {
        (
            ((x - self.pad_x) / self.scale).clamp(0.0, self.orig_w),
            ((y - self.pad_y) / self.scale).clamp(0.0, self.orig_h),
        )
    }

    /// 把原图像素坐标映射回 letterbox 空间（供 RoIAlign 在特征图上采样）。
    pub fn to_letterbox(&self, x: f32, y: f32) -> (f32, f32) {
        (x * self.scale + self.pad_x, y * self.scale + self.pad_y)
    }
}

/// 单路模型输出的密集特征图 `[C, H, W]`（行优先连续存储）。
pub struct EmbedMap {
    channels: usize,
    height: usize,
    width: usize,
    spatial_scale: f32,
    data: Vec<f32>,
}

impl EmbedMap {
    /// 对 letterbox 空间内的框 `(x1, y1, x2, y2)` 执行 `3×3` `RoIAlign`（`sampling_ratio=2, aligned=true`），
    /// 展平为 `C * 9` 维并做 L2 归一化，与 `torchvision.ops.roi_align` 语义逐项对齐。
    pub fn roi_align_l2(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> Vec<f32> {
        const OUT_H: usize = 3;
        const OUT_W: usize = 3;
        const SAMPLING: usize = 2;
        const INV_SAMPLES: f32 = 1.0 / (SAMPLING * SAMPLING) as f32;

        let c = self.channels;
        let h = self.height;
        let w = self.width;
        let hw = h * w;
        let h_f = h as f32;
        let w_f = w as f32;
        let h_max = (h - 1) as f32;
        let w_max = (w - 1) as f32;

        let roi_start_w = x1 * self.spatial_scale - 0.5;
        let roi_start_h = y1 * self.spatial_scale - 0.5;
        let roi_end_w = x2 * self.spatial_scale - 0.5;
        let roi_end_h = y2 * self.spatial_scale - 0.5;

        let bin_size_h = (roi_end_h - roi_start_h) / OUT_H as f32;
        let bin_size_w = (roi_end_w - roi_start_w) / OUT_W as f32;

        // 预计算 3×3×4 个采样点的双线性索引与权重，再按通道连续累加，避免内层重复算坐标。
        struct Sample {
            off00: usize,
            off01: usize,
            off10: usize,
            off11: usize,
            w00: f32,
            w01: f32,
            w10: f32,
            w11: f32,
        }

        let mut bin_samples: [[Option<Sample>; SAMPLING * SAMPLING]; OUT_H * OUT_W] =
            std::array::from_fn(|_| std::array::from_fn(|_| None));

        for ph in 0..OUT_H {
            for pw in 0..OUT_W {
                let bin_idx = ph * OUT_W + pw;
                let mut s_idx = 0;
                for iy in 0..SAMPLING {
                    let y = roi_start_h
                        + ph as f32 * bin_size_h
                        + (iy as f32 + 0.5) * bin_size_h / SAMPLING as f32;
                    for ix in 0..SAMPLING {
                        let x = roi_start_w
                            + pw as f32 * bin_size_w
                            + (ix as f32 + 0.5) * bin_size_w / SAMPLING as f32;
                        if y >= -1.0 && y <= h_f && x >= -1.0 && x <= w_f {
                            let yc = y.clamp(0.0, h_max);
                            let xc = x.clamp(0.0, w_max);
                            let y0 = yc.floor() as usize;
                            let x0 = xc.floor() as usize;
                            let y1 = (y0 + 1).min(h - 1);
                            let x1 = (x0 + 1).min(w - 1);
                            let ly = yc - y0 as f32;
                            let lx = xc - x0 as f32;
                            let hy = 1.0 - ly;
                            let hx = 1.0 - lx;
                            bin_samples[bin_idx][s_idx] = Some(Sample {
                                off00: y0 * w + x0,
                                off01: y0 * w + x1,
                                off10: y1 * w + x0,
                                off11: y1 * w + x1,
                                w00: hy * hx,
                                w01: hy * lx,
                                w10: ly * hx,
                                w11: ly * lx,
                            });
                        }
                        s_idx += 1;
                    }
                }
            }
        }

        let mut out = vec![0.0f32; c * OUT_H * OUT_W];
        let mut sq_norm = 0.0f32;

        for ch in 0..c {
            let plane = &self.data[ch * hw..(ch + 1) * hw];
            let out_ch = &mut out[ch * (OUT_H * OUT_W)..(ch + 1) * (OUT_H * OUT_W)];
            for (dst, samples) in out_ch.iter_mut().zip(bin_samples.iter()) {
                let mut acc = 0.0f32;
                for s in samples.iter().flatten() {
                    acc += s.w00 * plane[s.off00]
                        + s.w01 * plane[s.off01]
                        + s.w10 * plane[s.off10]
                        + s.w11 * plane[s.off11];
                }
                let val = acc * INV_SAMPLES;
                *dst = val;
                sq_norm += val * val;
            }
        }

        let inv_norm = 1.0 / sq_norm.sqrt().max(1e-12);
        for v in &mut out {
            *v *= inv_norm;
        }
        out
    }
}

/// 单次 JDE 推理的完整中间产物。
pub struct JdeOutput {
    pub detections: Vec<RawDetection>,
    pub embed_map: EmbedMap,
    pub letterbox: Letterbox,
}

/// 已加载并针对当前目标架构完成 codegen 的单路 YOLO26-JDE 推理模型。
pub struct JdeModel {
    model: Arc<TypedRunnableModel>,
    input_size: usize,
}

impl JdeModel {
    /// 从 NNEF 模型字节（支持未压缩 `.nnef.tar` 与 `.nnef.tgz`）加载并优化。
    ///
    /// 若输入模型以 FP16 权重存储，会在加载期经 [`FloatPrecisionTranslator`] 提升为 FP32，
    /// 使原生与 `wasm32` 运行时均走手写 FP32 SIMD 内核。模型在离线导出时已完成 `declutter()`，
    /// 此处直接调用 `optimize()` 执行目标架构 codegen 与权重打包，省去重复图重写开销。
    pub fn new(model_bytes: &[u8], input_size: usize) -> Result<Self> {
        let mut model = tract_nnef::nnef().model_for_read(&mut Cursor::new(model_bytes))?;

        let is_f16 = model
            .input_fact(0)
            .map(|f| f.datum_type == DatumType::F16)
            .unwrap_or(false);
        if is_f16 {
            model = FloatPrecisionTranslator::new(DatumType::F16, DatumType::F32)
                .translate_model(&model)?;
        }

        model.optimize()?;
        let model = model.into_runnable()?;
        Ok(Self { model, input_size })
    }

    /// 对一张图像做单路前向，返回过滤后的原始检测框与密集特征图。
    pub fn infer(&self, img: &image::DynamicImage, conf_threshold: f32) -> Result<JdeOutput> {
        let orig_w = img.width() as f32;
        let orig_h = img.height() as f32;
        let target = self.input_size as u32;

        // Letterbox：等比缩放并居中填充 114 灰边（与训练及推理预处理一致）。
        let scale = (target as f32 / orig_w).min(target as f32 / orig_h);
        let new_w = (orig_w * scale).round() as u32;
        let new_h = (orig_h * scale).round() as u32;

        let resized = img
            .resize_exact(new_w, new_h, image::imageops::FilterType::Triangle)
            .to_rgb8();

        let pad_x = (target - new_w) / 2;
        let pad_y = (target - new_h) / 2;

        // 填充背景色 114/255，通道按 NCHW 连续排列。
        let fill = 114.0f32 / 255.0;
        let plane = (target * target) as usize;
        let mut input_data = vec![fill; 3 * plane];
        let (red, rest) = input_data.split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);

        let raw = resized.as_raw();
        let row_bytes = (new_w as usize) * 3;
        for y in 0..new_h as usize {
            let src_row = &raw[y * row_bytes..(y + 1) * row_bytes];
            let dst_y = (y + pad_y as usize) * target as usize;
            let start = dst_y + pad_x as usize;
            let end = start + new_w as usize;
            for (pixel, ((r, g), b)) in src_row.as_chunks::<3>().0.iter().zip(
                red[start..end]
                    .iter_mut()
                    .zip(green[start..end].iter_mut())
                    .zip(blue[start..end].iter_mut()),
            ) {
                *r = pixel[0] as f32 / 255.0;
                *g = pixel[1] as f32 / 255.0;
                *b = pixel[2] as f32 / 255.0;
            }
        }

        let input_tensor: Tensor = tract_ndarray::Array4::from_shape_vec(
            (1, 3, self.input_size, self.input_size),
            input_data,
        )?
        .into();

        let outputs = self.model.run(tvec!(input_tensor.into()))?;
        if outputs.len() < 2 {
            bail!(
                "expected 2 JDE outputs (detections + embed_map), got {}",
                outputs.len()
            );
        }

        let letterbox = Letterbox {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            orig_w,
            orig_h,
        };

        let detections = Self::parse_detections(&outputs[0], conf_threshold, &letterbox)?;
        let embed_map = Self::parse_embed_map(&outputs[1], self.input_size)?;

        Ok(JdeOutput {
            detections,
            embed_map,
            letterbox,
        })
    }

    fn parse_detections(
        det_tensor: &TValue,
        conf_threshold: f32,
        lb: &Letterbox,
    ) -> Result<Vec<RawDetection>> {
        let output = det_tensor.to_plain_array_view::<f32>()?;

        // YOLO26 端到端输出：[1, num_detections, 6]
        // 每项 [x1, y1, x2, y2, confidence, class_id]（letterbox 空间）。
        // 外部模型（`Engine::from_bytes`）形状不符时须返回错误，不能在下面的索引处 panic。
        let shape = output.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[2] < 6 {
            bail!("expected detections of shape [1, N, >=6], got {:?}", shape);
        }

        let mut detections = Vec::new();
        for i in 0..shape[1] {
            let conf = output[[0, i, 4]];
            // 必须显式排除非有限值：`NaN < threshold` 恒为 false，单靠阈值比较会让
            // NaN 混进结果，再在后续按置信度排序时炸掉。
            if !conf.is_finite() || conf < conf_threshold {
                continue;
            }

            let (x_min, y_min) = lb.to_original(output[[0, i, 0]], output[[0, i, 1]]);
            let (x_max, y_max) = lb.to_original(output[[0, i, 2]], output[[0, i, 3]]);

            detections.push(RawDetection {
                x_min,
                y_min,
                x_max,
                y_max,
                confidence: conf,
                class_id: output[[0, i, 5]].round() as i32,
            });
        }

        Ok(detections)
    }

    fn parse_embed_map(embed_tensor: &TValue, input_size: usize) -> Result<EmbedMap> {
        let view = embed_tensor.to_plain_array_view::<f32>()?;
        let shape = view.shape();
        if shape.len() != 4 || shape[0] != 1 {
            bail!("expected embed_map of shape [1, C, H, W], got {:?}", shape);
        }
        let channels = shape[1];
        let height = shape[2];
        let width = shape[3];
        if channels == 0 || height == 0 || width == 0 {
            bail!("degenerate embed_map shape {:?}", shape);
        }
        // 输入为正方形，`spatial_scale` 只按高度推算，横纵共用；特征图非正方形说明模型不匹配。
        if height != width {
            bail!("expected square embed_map, got {:?}", shape);
        }
        let data = match view.as_slice() {
            Some(slice) => slice.to_vec(),
            None => view.iter().copied().collect(),
        };
        Ok(EmbedMap {
            channels,
            height,
            width,
            spatial_scale: height as f32 / input_size as f32,
            data,
        })
    }

    /// 按置信度降序做 NMS，抑制 IoU 超阈值的重复框。
    pub fn nms(boxes: &mut Vec<RawDetection>, iou_threshold: f32) {
        if boxes.len() <= 1 {
            return;
        }

        // total_cmp 对 NaN 也是全序，置信度异常时不会 panic。
        boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

        let mut kept: Vec<RawDetection> = Vec::new();
        for candidate in boxes.iter() {
            if kept.iter().all(|k| iou(candidate, k) <= iou_threshold) {
                kept.push(candidate.clone());
            }
        }

        *boxes = kept;
    }
}

fn iou(a: &RawDetection, b: &RawDetection) -> f32 {
    let inter_w = (a.x_max.min(b.x_max) - a.x_min.max(b.x_min)).max(0.0);
    let inter_h = (a.y_max.min(b.y_max) - a.y_min.max(b.y_min)).max(0.0);
    let inter_area = inter_w * inter_h;

    if inter_area == 0.0 {
        return 0.0;
    }

    let area_a = (a.x_max - a.x_min) * (a.y_max - a.y_min);
    let area_b = (b.x_max - b.x_min) * (b.y_max - b.y_min);

    inter_area / (area_a + area_b - inter_area)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x_min: f32, y_min: f32, x_max: f32, y_max: f32, confidence: f32) -> RawDetection {
        RawDetection {
            x_min,
            y_min,
            x_max,
            y_max,
            confidence,
            class_id: 0,
        }
    }

    #[test]
    fn iou_is_zero_when_disjoint_and_one_when_identical() {
        let a = det(0.0, 0.0, 10.0, 10.0, 1.0);
        assert_eq!(iou(&a, &det(20.0, 20.0, 30.0, 30.0, 1.0)), 0.0);
        assert!((iou(&a, &a) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn iou_matches_hand_computed_overlap() {
        // 交 = 5x10 = 50，并 = 100 + 100 - 50 = 150。
        let got = iou(
            &det(0.0, 0.0, 10.0, 10.0, 1.0),
            &det(5.0, 0.0, 15.0, 10.0, 1.0),
        );
        assert!((got - 50.0 / 150.0).abs() < 1e-6, "got {got}");
    }

    #[test]
    fn nms_keeps_highest_confidence_and_drops_overlaps() {
        let mut boxes = vec![
            det(0.0, 0.0, 10.0, 10.0, 0.6),
            det(0.5, 0.5, 10.5, 10.5, 0.9), // 与上面高度重叠，置信度更高
            det(50.0, 50.0, 60.0, 60.0, 0.7), // 不重叠，应保留
        ];
        JdeModel::nms(&mut boxes, 0.5);
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0].confidence, 0.9); // 按置信度降序
        assert_eq!(boxes[1].confidence, 0.7);
    }

    #[test]
    fn nms_does_not_panic_on_nan_confidence() {
        // 置信度排序必须对 NaN 全序，否则模型给出异常分值时会 panic。
        let mut boxes = vec![
            det(0.0, 0.0, 10.0, 10.0, f32::NAN),
            det(50.0, 50.0, 60.0, 60.0, 0.7),
        ];
        JdeModel::nms(&mut boxes, 0.5);
        assert_eq!(boxes.len(), 2);
    }

    #[test]
    fn letterbox_round_trips_original_and_letterbox_coords() {
        // 原图 300x150 → 384x384：scale=1.28，缩放后 384x192，上下各留 96 像素。
        let lb = Letterbox {
            scale: 1.28,
            pad_x: 0.0,
            pad_y: 96.0,
            orig_w: 300.0,
            orig_h: 150.0,
        };
        let (x, y) = lb.to_original(128.0, 96.0);
        assert!((x - 100.0).abs() < 1e-3, "x={x}");
        assert!(y.abs() < 1e-3, "y={y}");
        let (lx, ly) = lb.to_letterbox(x, y);
        assert!((lx - 128.0).abs() < 1e-3, "lx={lx}");
        assert!((ly - 96.0).abs() < 1e-3, "ly={ly}");
    }

    #[test]
    fn letterbox_clamps_outside_original_bounds() {
        let lb = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 100.0,
            orig_h: 50.0,
        };
        assert_eq!(lb.to_original(-30.0, 999.0), (0.0, 50.0));
    }

    #[test]
    fn roi_align_l2_preserves_constant_channel_ratios_and_unit_norm() {
        // 2 通道常数特征图：通道 0 全 3.0，通道 1 全 4.0 -> 展平 18 维，L2 归一化后应精确保持 3:4 比例且单位范数。
        let h = 8;
        let w = 8;
        let mut data = vec![3.0f32; h * w];
        data.extend(vec![4.0f32; h * w]);
        let em = EmbedMap {
            channels: 2,
            height: h,
            width: w,
            spatial_scale: 0.25,
            data,
        };
        let feat = em.roi_align_l2(4.0, 4.0, 28.0, 28.0);
        assert_eq!(feat.len(), 2 * 9);
        let norm: f32 = feat.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
        let expected_c0 = 3.0 / (5.0 * 3.0); // 9 个相同值，sqrt(9*(3^2+4^2)) = 15
        let expected_c1 = 4.0 / (5.0 * 3.0);
        for &v in &feat[..9] {
            assert!((v - expected_c0).abs() < 1e-5, "v={v}");
        }
        for &v in &feat[9..] {
            assert!((v - expected_c1).abs() < 1e-5, "v={v}");
        }
    }

    #[test]
    fn roi_align_l2_interpolates_linear_gradient_accurately() {
        // 单通道线性梯度 f(y, x) = x，检查 RoI [0, 0, 24, 24]（spatial_scale=0.25 -> [0, 6]）的 3 列均值。
        let h = 8;
        let w = 8;
        let mut data = Vec::with_capacity(h * w);
        for _y in 0..h {
            for x in 0..w {
                data.push(x as f32);
            }
        }
        let em = EmbedMap {
            channels: 1,
            height: h,
            width: w,
            spatial_scale: 0.25,
            data,
        };
        // roi_start_w = -0.5, roi_end_w = 5.5 -> bin 0 覆盖 [-0.5, 1.5] 中心 0.5，bin 1 中心 2.5，bin 2 中心 4.5
        let feat = em.roi_align_l2(0.0, 0.0, 24.0, 24.0);
        assert_eq!(feat.len(), 9);
        // 3 行相同；列比例应为 0.5 : 2.5 : 4.5 = 1 : 5 : 9
        let ratio_1_0 = feat[1] / feat[0];
        let ratio_2_0 = feat[2] / feat[0];
        assert!((ratio_1_0 - 5.0).abs() < 1e-4, "ratio_1_0={ratio_1_0}");
        assert!((ratio_2_0 - 9.0).abs() < 1e-4, "ratio_2_0={ratio_2_0}");
    }

    fn tvalue(shape: &[usize]) -> TValue {
        tract_ndarray::ArrayD::<f32>::zeros(shape)
            .into_tensor()
            .into_tvalue()
    }

    #[test]
    fn parse_detections_rejects_mismatched_shapes_instead_of_panicking() {
        let lb = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 384.0,
            orig_h: 384.0,
        };
        assert!(JdeModel::parse_detections(&tvalue(&[1, 3, 6]), 0.1, &lb).is_ok());
        for bad in [&[1, 3, 5][..], &[3, 6], &[1, 1, 3, 6], &[2, 3, 6]] {
            assert!(
                JdeModel::parse_detections(&tvalue(bad), 0.1, &lb).is_err(),
                "shape {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn parse_embed_map_rejects_mismatched_shapes() {
        assert!(JdeModel::parse_embed_map(&tvalue(&[1, 4, 96, 96]), 384).is_ok());
        for bad in [
            &[4, 96, 96][..],
            &[1, 4, 96, 48],
            &[1, 0, 96, 96],
            &[2, 4, 96, 96],
        ] {
            assert!(
                JdeModel::parse_embed_map(&tvalue(bad), 384).is_err(),
                "shape {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn roi_align_l2_handles_out_of_bounds_roi_without_nan() {
        let em = EmbedMap {
            channels: 2,
            height: 4,
            width: 4,
            spatial_scale: 0.25,
            data: vec![1.0f32; 2 * 16],
        };
        let feat = em.roi_align_l2(100.0, 100.0, 200.0, 200.0);
        assert_eq!(feat.len(), 18);
        assert!(feat.iter().all(|v| v.is_finite() && *v == 0.0));
    }
}
