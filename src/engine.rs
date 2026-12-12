//! 推理编排：解码 → 单路 YOLO26-JDE 推理（检测框 + 特征图）→ NMS/Top-K 过滤 → RoIAlign 特征提取。
//!
//! 纯逻辑，产物为 [`crate::types::DetectResult`]（检测框 + 特征）；序列化由调用方实现。
use anyhow::Result;

use crate::jde::JdeModel;
use crate::perf::PerfTimer;
use crate::types::{BoundingBox, DetectResult, Detection, PerfTimings};

/// 答案格数量上限，用于限制检测异常时的框数。
///
/// 取值显著大于提示词字数：答案网格含有干扰字，格数通常多于字数。
/// 重复框由 NMS 消除，应点击的格子由调用方的指派确定。
const MAX_ANS: usize = 8;

/// 调用方未指定时使用的检测置信度阈值。
///
/// 检测分数近乎二值：真答案格多在 0.8 以上，误检要到 0.005 以下才出现。取值落在这段空档里，
/// 以召回笔画稀疏或贴边被截断的格；超量由 `MAX_ANS` 截断兜底。
const DEFAULT_CONF_THRESHOLD: f32 = 0.1;

/// 由提示框相对图像宽度的比例标定提示词字数 k（分辨率无关，对高度裁紧抖动免疫）。
///
/// k 不得由检测到的答案格数量推断：答案网格含有不应点击的干扰字，格数通常多于字数
/// （常见多一个），据此推断将导致点击错误。
///
/// 在 6,146 张真实样本（344px 图宽）上 k=2/3/4 宽度分别为 [44.8,63.2] / [76.5,90.5] /
/// [101.4,116.1]，相邻档位之间存在 >10px 空白隔离带，准确率 100.00%。
pub fn prompt_char_count_from_width(prompt_width: f32, image_width: f32) -> usize {
    let rel_w = prompt_width / image_width.max(1.0);
    if rel_w < 69.5 / 344.0 {
        2
    } else if rel_w < 96.0 / 344.0 {
        3
    } else {
        4
    }
}

/// 承载已加载模型的推理引擎（一次加载，多次求解；无内部可变状态，可跨线程并发调用）。
pub struct Engine {
    jde: JdeModel,
}

// 编译期保证 Engine 为 Send + Sync：多线程调用方可直接共享 `&Engine` 并发求解。
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
};

impl Engine {
    /// 单路 YOLO26-JDE 输入尺寸（384×384）。
    const INPUT_SIZE: usize = 384;

    /// 内嵌生产模型（未压缩 FP16 预 declutter NNEF tar；随 core 编入产物，wasm/native 统一路径）。
    const MODEL: &'static [u8] = include_bytes!("../modeldata/yolo26n_jde_gt_v3_384_fp16.nnef.tar");

    /// 加载内嵌生产模型构造推理引擎。
    pub fn new() -> Result<Self> {
        Self::from_bytes(Self::MODEL)
    }

    /// 从外部 NNEF 模型字节构造推理引擎。模型须满足的输入输出约定见 README。
    pub fn from_bytes(model_bytes: &[u8]) -> Result<Self> {
        let jde = JdeModel::new(model_bytes, Self::INPUT_SIZE)?;
        Ok(Self { jde })
    }

    /// 单路联合检测 + RoIAlign 特征提取。`timer` 由调用方提供（不需要计时就传禁用的计时器）。
    pub fn detect_and_extract(
        &self,
        image_bytes: &[u8],
        conf_threshold: f32,
        timer: &PerfTimer,
    ) -> Result<DetectResult> {
        let total_start = std::time::Instant::now();

        // 1. 图像解码
        timer.start("preprocess");
        let img = image::load_from_memory(image_bytes)?;
        timer.stop("preprocess");

        // 2. 单路前向：同时产出检测框与 stride-4 密集特征图
        timer.start("yolo_infer");
        let conf_threshold = if conf_threshold > 0.0 {
            conf_threshold
        } else {
            DEFAULT_CONF_THRESHOLD
        };
        let jde_out = self.jde.infer(&img, conf_threshold)?;
        timer.stop("yolo_infer");

        // 3. class 0 后处理：NMS 去重 + Top-K 兜底
        let mut ans_boxes: Vec<_> = jde_out
            .detections
            .iter()
            .filter(|d| d.class_id == 0)
            .cloned()
            .collect();
        JdeModel::nms(&mut ans_boxes, 0.5);
        if ans_boxes.len() > MAX_ANS {
            ans_boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
            ans_boxes.truncate(MAX_ANS);
        }

        // class 1：取置信度最高的提示词整体框
        let prompt_box = jde_out
            .detections
            .iter()
            .filter(|d| d.class_id == 1)
            .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
            .cloned();

        let img_w = img.width() as f32;
        let k = prompt_box.as_ref().map_or(0usize, |pb| {
            prompt_char_count_from_width(pb.x_max - pb.x_min, img_w)
        });

        // 4. 在共享特征图上做 3×3 RoIAlign + L2 归一化（零二次推理，计入 crop_resize_ms）
        timer.start("crop_resize");
        let lb = jde_out.letterbox;
        let em = &jde_out.embed_map;

        let mut out_detections: Vec<Detection> = Vec::with_capacity(ans_boxes.len());
        let mut answer_features: Vec<Vec<f32>> = Vec::with_capacity(ans_boxes.len());

        for det in &ans_boxes {
            let (lx1, ly1) = lb.to_letterbox(det.x_min, det.y_min);
            let (lx2, ly2) = lb.to_letterbox(det.x_max, det.y_max);
            answer_features.push(em.roi_align_l2(lx1, ly1, lx2, ly2));
            out_detections.push(Detection {
                bbox: BoundingBox {
                    x_min: det.x_min,
                    y_min: det.y_min,
                    x_max: det.x_max,
                    y_max: det.y_max,
                },
                confidence: det.confidence,
                class_id: det.class_id,
            });
        }

        let mut prompt_features: Vec<Vec<f32>> = Vec::with_capacity(k);
        let out_prompt_box = prompt_box.as_ref().map(|pb| {
            // 按标定出的字数 k 等分提示框。
            let seg_width = (pb.x_max - pb.x_min) / (k.max(1)) as f32;
            for i in 0..k {
                let x_min = pb.x_min + i as f32 * seg_width;
                let (lx1, ly1) = lb.to_letterbox(x_min, pb.y_min);
                let (lx2, ly2) = lb.to_letterbox(x_min + seg_width, pb.y_max);
                prompt_features.push(em.roi_align_l2(lx1, ly1, lx2, ly2));
            }
            BoundingBox {
                x_min: pb.x_min,
                y_min: pb.y_min,
                x_max: pb.x_max,
                y_max: pb.y_max,
            }
        });
        timer.stop("crop_resize");

        Ok(DetectResult {
            detections: out_detections,
            answer_features,
            prompt_features,
            prompt_box: out_prompt_box,
            perf: PerfTimings {
                preprocess_ms: timer.elapsed_ms("preprocess"),
                yolo_infer_ms: timer.elapsed_ms("yolo_infer"),
                crop_resize_ms: timer.elapsed_ms("crop_resize"),
                siamese_infer_ms: 0,
                total_ms: total_start.elapsed().as_millis() as i64,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_char_count_from_width_handles_bands_scaling_and_flat_boxes() {
        // 344px 标准宽度下三档典型值与边界
        assert_eq!(prompt_char_count_from_width(56.0, 344.0), 2);
        assert_eq!(prompt_char_count_from_width(69.4, 344.0), 2);
        assert_eq!(prompt_char_count_from_width(69.6, 344.0), 3);
        assert_eq!(prompt_char_count_from_width(84.0, 344.0), 3);
        assert_eq!(prompt_char_count_from_width(95.9, 344.0), 3);
        assert_eq!(prompt_char_count_from_width(96.1, 344.0), 4);
        assert_eq!(prompt_char_count_from_width(108.5, 344.0), 4);
        // 分辨率等比缩放不变性（2x 图宽）
        assert_eq!(prompt_char_count_from_width(112.0, 688.0), 2);
        assert_eq!(prompt_char_count_from_width(168.0, 688.0), 3);
        assert_eq!(prompt_char_count_from_width(217.0, 688.0), 4);
    }

    #[test]
    fn engine_from_bytes_rejects_invalid_model() {
        assert!(Engine::from_bytes(b"not nnef").is_err());
    }
}
