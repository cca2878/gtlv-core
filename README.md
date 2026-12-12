# gtlv-core

gt 点选验证码的推理核心，以纯 Rust 实现；可选提供滑动验证码的缺口定位。

对于一张验证码图像，本 crate 输出答案格的位置、各答案格与提示词各字的特征向量，以及提示词字数 k。特征到点击坐标的转换由调用方完成，其规格见[匹配契约](#匹配契约)一节。

- **联合检测与特征提取**：单路 YOLO26-JDE（NNEF），单次前向同时输出提示框、答案格与 stride-4 密集特征图，经 `3×3 RoIAlign` + L2 归一化得到各目标的 576 维嵌入
- **字数标定**：依据提示框相对图像宽度的比例得出 k（对提示框高度抖动免疫），不依赖检测到的答案格数量
- **滑动缺口定位（`slide` feature，默认关闭）**：还原乱序下发的滑动背景并定位缺口水平位置，输入为 PNG/JPEG 字节

本 crate 不含网络 I/O 与跨语言绑定，行为确定。推理后端采用 [tract](https://github.com/sonos/tract) 的 NNEF 加载器，为纯 Rust 实现，不依赖 ONNX Runtime 或 CGO，可编译至 `wasm32-wasip1` 及各原生 target。

## 用法

模型已内置，构造完成后即可求解。模型加载与目标架构 codegen 需数百毫秒，因此实例应在进程内复用；`Engine` 为 `Send + Sync` 且无内部可变状态，原生多线程环境下可直接共享引用并发调用。

```rust
use gtlv_core::{Engine, PerfTimer};

let engine = Engine::new()?;                     // 加载内置模型，每进程执行一次
let timer = PerfTimer::new(false);               // 传入 true 可获得分阶段耗时

let result = engine.detect_and_extract(&image_bytes, 0.1, &timer)?;

let m = result.detections.len();                 // 答案格数量，含干扰字
let k = result.prompt_features.len();            // 提示词字数
for (detection, features) in result.detections.iter().zip(&result.answer_features) {
    // detection.bbox 为原图像素坐标，features 为该答案格的 L2 归一化嵌入（当前为 576 维）
}
```

`detections` 与 `answer_features` 一一对应且顺序一致；`prompt_features` 按提示词自左至右排列。若 `prompt_box` 为 `None`、k 不在 2 至 4 之间，或 m 小于 k，则表明该图像无法求解，应更换图像重试。

`Engine::from_bytes(&model_bytes)` 可从外部模型字节构造引擎。模型须满足以下约定，输出形状不符时返回错误：

- NNEF 格式（`.nnef.tar` 或 `.nnef.tgz`）；加载流程不执行 `declutter`，模型应在导出时完成
- 输入为 `[1, 3, 384, 384]`，F32 或 F16；F16 模型在加载时整体转为 F32 计算
- 第一个输出为检测结果 `[1, N, 6]`，每行为 letterbox 坐标系下的 `x1, y1, x2, y2, 置信度, 类别`（类别 0 为答案格，1 为提示框）
- 第二个输出为特征图 `[1, C, H, H]`，特征维度为 `C × 9`

依赖声明：

```toml
gtlv-core = { git = "https://github.com/cca2878/gtlv-core", rev = "..." }
# 需要滑动缺口定位时启用 slide：
# gtlv-core = { git = "https://github.com/cca2878/gtlv-core", rev = "...", features = ["slide"] }
```

## 模型内置

生产模型以未压缩的 FP16 预 `declutter` NNEF tar（`modeldata/yolo26n_jde_gt_v3_384_fp16.nnef.tar`，约 **5.86 MB**）经 `include_bytes!` 编入 crate，依赖本 crate 即自动获得，无需外部模型文件、文件系统挂载或临时目录。

模型以 FP16 存储，加载时转为 FP32 计算。模型文件未经压缩，由外层分发格式（如 `.wasm.zst`、wheel 的 ZIP）统一压缩。

更换模型的方式为替换 `modeldata/` 下的文件并重新编译调用方产物，或在运行时使用 `Engine::from_bytes`。

## 匹配契约

将提示词指派至答案格的实现不在本 crate 内。该步骤为纯数学计算——欧氏距离与矩形最优指派——既不依赖推理引擎，也不涉及跨语言边界，宜由各调用方以其语言的惯用方式实现。

算法规格见 [`docs/matching.md`](docs/matching.md)，其中包含前置校验、指派约束，以及影响结果正确性的精度要求（距离须以 f64 累加）。遵循该规格的不同语言实现将产生一致的点击顺序。

## 构建

Rust 版本及所需 target 由 `rust-toolchain.toml` 声明，rustup 将自动安装。

```bash
cargo test
cargo test --all-features
cargo build --release --target wasm32-wasip1   # 供 WASM 调用方使用（默认不含 slide）
```

## 许可

[AGPL-3.0-only](./LICENSE)，与 gtlv 系其余项目及上游 Amorter/biliTicker_gt 保持一致。
