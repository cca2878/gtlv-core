//! 领域数据类型：推理引擎的产物模型（纯 Rust，无序列化/无跨语言绑定）。
//!
//! 序列化与跨语言对象转换由各调用方针对这些类型自行实现。

#[derive(Clone, Copy, Default)]
pub struct BoundingBox {
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
}

#[derive(Clone, Copy)]
pub struct Detection {
    pub bbox: BoundingBox,
    pub confidence: f32,
    pub class_id: i32,
}

/// 分阶段耗时（毫秒）。gtlv-go 的 WASM 线缆格式按此字段布局序列化，改名或删字段会破坏其解析。
#[derive(Clone, Copy, Default)]
pub struct PerfTimings {
    /// 图像解码。
    pub preprocess_ms: i64,
    /// 单路 JDE 前向（letterbox + 推理 + 输出解析）。
    pub yolo_infer_ms: i64,
    /// 在共享特征图上做 RoIAlign 取特征。
    pub crop_resize_ms: i64,
    /// 恒为 0：特征来自检测的同一次前向，已无独立的特征推理阶段；仅为线缆布局占位。
    pub siamese_infer_ms: i64,
    pub total_ms: i64,
}

/// 推理结果（引擎产物）。answer_features 与 detections 一一对应；prompt_features 按位置排列。
#[derive(Default)]
pub struct DetectResult {
    pub detections: Vec<Detection>,
    pub prompt_box: Option<BoundingBox>,
    pub answer_features: Vec<Vec<f32>>,
    pub prompt_features: Vec<Vec<f32>>,
    pub perf: PerfTimings,
}
