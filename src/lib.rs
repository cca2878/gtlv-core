//! gtlv 求解的纯 Rust functional core。
//!
//! 包含单路 YOLO26-JDE 检测与特征图推理、RoIAlign 特征提取、基于宽度的提示词字数标定，以及可选的
//! 滑动缺口定位（`slide` feature）。本 crate 无跨语言绑定、无网络 I/O，行为确定；WASM 与 Python
//! 等跨语言绑定由各调用方自行编写。
//!
//! 产物是 [`types::DetectResult`]（检测框 + 特征 + k）。把提示词指派到答案格不在本 crate 内，
//! 由调用方按算法契约 `docs/matching.md` 实现（含必须以 f64 累加距离等精度约定）。

pub mod engine;
pub mod jde;
pub mod perf;
#[cfg(feature = "slide")]
pub mod slide;
pub mod types;

pub use engine::Engine;
pub use perf::PerfTimer;
pub use types::{BoundingBox, DetectResult, Detection, PerfTimings};
