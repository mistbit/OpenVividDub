# OpenVividDub 端到端实测问题总结与 TODO 清单

> 基于 8.5 分钟真实 B 站科普视频（`43828514732-1-192.mp4`，`1280×720` 16:9 @ 30fps，时长 `511.58s`，大小 `49.3 MB`）在 **Apple M2 16GB** 上跑完 `full` 模式全 8 步（`01_ingest → 08_render`）的实测数据、自动校验结果与成片抽帧核验整理。
>
> 本文档仅做问题归因与改造规划记录，与 [KNOWN_ISSUES.md](KNOWN_ISSUES.md) 互补：后者维护历史已知边界，本文档聚焦本次真实长视频暴露出的**高优待办与工程修复项**。

---

## 一、实测基线概览

| 维度 | 实测结果 |
| :--- | :--- |
| **测试片源** | `1280×720` 30fps、`511.58s`（8 分 32 秒）、`49.3 MB`、2 名说话人（主讲 78 句 + 插播原声 4 句）、含封面大字 / 人物花字 / PPT 对比表格 / 底部中文硬字幕 |
| **总耗时 / RTF** | `2010.6s`（约 `33.5 min`，`3.93x RT`） |
| **总 API 费用** | `¥0.0423`（仅 `04_translate` 调用 LLM，其余 7 步 100% 本地运行） |
| **耗时分布 Top 3** | `02_separate` `632.5s`（`31.5%`） > `07a_detect_subs` `531.3s`（`26.4%`） > `05_dub` `340.8s`（`17.0%`） > `07b_erase` `221.9s`（`11.0%`） > `03_transcribe` `170.2s`（`8.5%`） |
| **表现优异的环节** | 03 多说话人分离（2 人均准确提取高 SNR 参考音）；05 英文回译 `WER = 0.39%`；06 静音借位后 `max_speed = 1.00x`、`-14.0 LUFS`、`0` 重叠；08 成片 `av_duration_drift_ms = 0.0 ms`、`0` 字幕重叠/溢出；常规镜头字幕擦除与替换干净 |
| **暴露出的主要问题** | **07A 硬字幕检测在 PPT/封面/花字混排场景误判与漏擦**；**08 渲染成片体积膨胀 7 倍**；**01 容器尾部填充误报 FAIL**；**纯口播分离与长片 OCR 耗时偏高**；**长流程缺少断点续跑与 CLI 参数透传** |

---

## 二、问题深度总结与根因定位

### P0（核心体验缺陷：直接影响成片画面质量）

#### [ISSUE-01] `07A` 按字符数优先选主簇，导致 PPT 表格页“反客为主”且真实底部字幕漏擦
- **现象与实测证据**：在 `108–135s` 的“L2 和 L3 到底差在哪？”PPT 表格页中（如 `120s` 抽帧），新渲染的英文字幕背后透出未被擦除的原始中文底部字幕（`而L3级有条件自动驾驶，发生了一个本质变化。`）；同时 `subtitle_masks.json` 在 `108–135s` 反而把表格中段（`y=359..558`）标成了多条 `subtitle` 事件。
- **代码根因**：[`src/open_vivid_dub/providers/erasers.py`](../src/open_vivid_dub/providers/erasers.py) 中：
  - `classify_text_region()`（L110）将 `yc >= 0.52` 的所有水平居中区域均归为 `subtitle` 候选，覆盖了屏幕下半区直至垂直中线（720p 下 `y >= 374px`）。
  - `group_frame_ocr_boxes()`（L158-L167）按 `(总字符数, 最底 y2)` 选取唯一 `primary` 字幕簇。当画面中下部同时存在密集 PPT 表格（60+ 字）与底部单行硬字幕（~20 字）时，**PPT 表格凭借字数更多抢走 `subtitle` 标签，真正的底部字幕反被降级到 `other_boxes`（`scene`）而跳过擦除**。

#### [ISSUE-02] `07A` 缺乏视频级字幕 Y 轴基线与字高先验，中屏图文频繁误判
- **现象与实测证据**：全片 `123` 条 `subtitle` 事件中，`97` 条稳定落在常规底部字幕带（`y1 >= 580`，即 `y_norm ∈ [0.80, 0.96]`），但有 `26` 条上探至中屏（`y1 < 580`），其中 `13` 条完全位于中屏（`y2 < 580`，如 `40–45s` 引文注释、`108–135s` PPT 表格、`222–237s` 与 `453–464s` 正文条文）。
- **代码根因**：当前仅靠单帧静态阈值 `yc >= 0.52` 逐帧独立判断，没有在全片 OCR 采样完成后统计高置信字幕行的主分布带（Y 坐标众数区间、典型行高分布）做二次过滤或权重加权。

#### [ISSUE-03] `07A` 垂直行距聚类阈值对大字封面与人物花字过度连锁，产生巨型涂抹框
- **现象与实测证据**：全片出现 `17` 条高度 `> 120px` 的异常 `subtitle` 擦除框：
  - **片头封面（`0.0–1.93s`）**：开场不到 2 秒的全宽封面大标题（`x=23..1161, y=349..702, h=353px`）被判为字幕，导致前 1.9 秒封面下半屏出现巨幅 Telea 涂抹块。
  - **人物头衔花字 / PPT 注释与字幕粘连**：如 `14.9–19.9s`（`h=218px`，“余承东 华为常务董事…”与底部字幕粘连）、`197–204s`（`h=270px`）、`242–247s`（`h=170px`）。
- **代码根因**：[`providers/erasers.py`](../src/open_vivid_dub/providers/erasers.py) L146-L155 使用 `max_vgap = max(28.0, avg_h * 1.65)` 且未限制簇内字高一致性与总高度上限。当画面含大字号封面或紧邻字幕上方的花字时，`avg_h` 被拉大导致纵向连锁吸附，把非字幕图形一并吞入擦除掩码。

#### [ISSUE-04] `07A` 干扰轨迹仅按 IoU 合并，未校核文本变化与时间跨度
- **现象与实测证据**：`subtitle_masks.json` 中出现两条横跨 `453s` 的异常 `scene` 事件：`[12.00–465.00s] y=644..682` 与 `[110.00–465.00s] y=609..647`，文本内容与时间区间完全错位。
- **代码根因**：[`providers/erasers.py`](../src/open_vivid_dub/providers/erasers.py) L409-L415 合并 `distractor_tracks` 时，条件为 `_bbox_iou >= 0.35 or (text_similarity >= 0.70 and ...)`——只要位置重叠（即使文本完全不同、中间隔了几分钟），就会不断延长同一条 `distractor_track` 的 `end_frame`。

---

### P1（工程健壮性、产物规格与长视频吞吐）

#### [ISSUE-05] `01_ingest` 对真实 MP4 音频容器尾部填充触发 `verify_ingest` 硬 `FAIL`
- **现象与实测证据**：B 站源片视频流时长 `511.5346s`（`start_time=0.021s`），容器音频流标注 `511.5784s`，FFmpeg 解码出的 `source_audio_48k.wav` 为 `511.7440s`（AAC 编码器 edit-list / 尾部帧填充）。`ovd ingest` 校验算得 `av_duration_drift_ms = 209.4 ms > 50 ms`，直接报 `FAIL` 并以退出码 `1` 退出；而后续 `08_render` 成片实际音画偏差已修正为 `0.0 ms`。
- **代码根因**：[`src/open_vivid_dub/atoms/ingest.py`](../src/open_vivid_dub/atoms/ingest.py) L311-L317 将 `abs(v.duration_sec - info_48k.duration_sec) > 150 ms` 一律判为 `FAIL`，且提取 WAV 时未针对容器时长或流起始偏移做对齐/裁剪提示。

#### [ISSUE-06] `08_render` VideoToolbox 固定码率档位导致输出成片体积膨胀 7 倍
- **现象与实测证据**：源 720p 视频码率 `771 kbps`（`49.3 MB`），但成片 `final_dubbed.mp4` 膨胀至 **`347.44 MB`（7.0x）**。
- **代码根因**：[`src/open_vivid_dub/atoms/render.py`](../src/open_vivid_dub/atoms/render.py) L352-L360 `_adaptive_videotoolbox_bitrate()` 仅按分辨率像素数硬编码码率（720p 固定 `5500k`），完全忽略输入视频本身码率与内容复杂度（科普 PPT 静态帧占比高，极不需要 5.5 Mbps）。

#### [ISSUE-07] `02_separate` 对纯口播无 BGM 视频耗时过长（占总耗时 `31.5%`）
- **现象与实测证据**：本片全片几乎为纯干声口播（分离后 BGM RMS 仅 `2–4 / 32768 ≈ -78 dBFS`，`bgm_vocal_band_leak_ratio = 0.0011`），但在 M2 16GB 上仍跑满 64 个 chunk 的 BS-RoFormer 推理，耗时 **`632.5s`（10.5 分钟）**。
- **代码根因**：[`src/open_vivid_dub/atoms/separate.py`](../src/open_vivid_dub/atoms/separate.py) 与 `pipeline.py` 缺少纯人声检测旁路与手动跳过开关（呼应 `KNOWN_ISSUES.md` `SEP-04`）。

#### [ISSUE-08] `07A` 长视频 RapidOCR 扫描吞吐瓶颈（占总耗时 `26.4%`）
- **现象与实测证据**：8.5 分钟 720p 视频执行 `detect-subs` 耗时 **`531.3s`（8.9 分钟，约 `1.04x RT`）**，与分离阶段合计占去近六成总耗时。
- **代码根因**：[`providers/erasers.py`](../src/open_vivid_dub/providers/erasers.py) L340-L398 每隔 `full_frame_stride`（约每 2.5s）执行一次整帧 OCR，且在动态 B-roll 镜头下基于全裁剪区均值的像素跳过条件（`mean < 1.8 and p95 < 6.0`）命中率低，导致大量帧重复执行完整 CPU ONNX OCR。

#### [ISSUE-09] `ovd run` 长视频执行缺少断点续跑（Resume）与实时进度反馈
- **现象与实测证据**：8.5 分钟视频端到端需 `~33.5 min`。一旦中途发生网络超时、系统休眠或进程重启，`run_pipeline()`（[`src/open_vivid_dub/pipeline.py`](../src/open_vivid_dub/pipeline.py) L39）只能从头重跑，无法复用已落盘的 `01_ingest`…`07_erase` 阶段产物；且执行过程中缺少逐阶段开始/完成与耗时日志打印。

---

### P2（质量精修、CLI 易用性与评估口径）

#### [ISSUE-10] `ovd run` CLI 未透传 `--glossary` 等常用参数
- **现象与实测证据**：自动术语提取将“享界 V8”译为 `Luxeed V8`（智界为 Luxeed，享界英文官方名一般为 `Stelato`）。虽然 `pipeline.py:47` 已支持 `glossary` 参数，但 [`src/open_vivid_dub/cli.py`](../src/open_vivid_dub/cli.py) L777 `run_pipeline_cmd` 未暴露 `--glossary`，用户无法在 `ovd run` 中直接指定品牌/人名译法。

#### [ISSUE-11] `03` 专有名词同音字与 `04/05` 极短独立句评估口径抖动
- **现象与实测证据**：
  - `03_transcribe` 偶发同音字（`seg_0009`“享界V8”→“想借V8”）及中文数字 ITN（“L三级 / L二”）；虽 04 LLM 全局上下文自动纠偏了大部分，但缺少 `--hotwords` 入口或 07A 字幕文本辅助校对。
  - 极短独立句（`< 1.0s`，如 `seg_0015` `0.32s`“第一。”、`seg_0075` `0.48s`“结尾。”、`seg_0011` `0.96s`“开车不能睡觉。”、`seg_0004` `1.12s`）在 `04_translate` 触发语速 `WARN`（`1.75x`），在 `05_dub` 触发 `duration_ratio_p95 = 1.322x`（`WARN`）及 WeSpeaker 短片段声纹相似度骤降（`seg_0004` `0.2622`，拉低整体 `speaker_cosine_sim_mean = 0.5896`）。但实际在 `06_mix` 借位后全部以 `1.00x` 无损对齐。

#### [ISSUE-12] 复杂图文场景字幕可读性兜底策略未自动化/引导化
- **现象与实测证据**：在科普 PPT/图文混排视频中，即便存在个别难以完全擦净的静态叠加文字或底边花字，开启 `--box-backdrop`（半透明字幕底框）即可显著提升英文字幕可读性并遮盖偶发残留，但默认关闭且目前无自动提示或推荐策略。

---

## 三、可执行 TODO 清单

### P0 — 07A 硬字幕检测算法重构（最高优先）

- [x] **TODO-01 [07A] 实现两阶段“全局字幕带先验”推断（`providers/erasers.py`）**
  - **方案**：采样结束后，先基于全片所有候选中下区文本框的 `y_center / y2 / line_height` 构建直方图或核密度众数，定位主字幕 Y 轴基线区间（例如 720p 下自动锁定 `[600, 690]`）及典型单行字高 `H_sub`（±35% 容差）；仅对落入主字幕带且字高匹配的文本框优先归类为 `subtitle`。
  - **验收**：对本片 `43828514732-1-192.mp4` 实测，中屏 PPT 表格（`108–135s`、`222–237s`、`453–464s`）误判为 `subtitle` 数量降至 `0`，`120s` 帧底部中文字幕 `100%` 命中并擦净。
- [x] **TODO-02 [07A] 修复 `group_frame_ocr_boxes()` 主簇选择优先级与垂直聚类上限（`providers/erasers.py`）**
  - **方案**：
    1. 将 `primary` 簇排序键从 `(总字符数, y2)` 改为**底部字幕带匹配度 / 位置优先级优先**（例如优先靠近底部主字幕基线，不再被中屏长文本 PPT 抢占）。
    2. 限制垂直聚类行距（仅合并字高相近 `0.6x–1.5x` 且行间距合理 `<= min(40px, 1.15 * median_sub_h)` 的连续 1–2 行），增加单字幕事件高度上限（如 `<= 0.22 * height`）及片头全宽大字封面过滤规则，并输出逐行紧凑 `line_bboxes`。
  - **验收**：`0.0–1.93s` 片头封面不再被误擦（`h=353px` 消失），`14.9–19.9s` / `197–204s` / `242–247s` 人物头衔花字不再与底部字幕粘连；既有 L0/L1 基准（`tc02 / tc05`）保持 `F1 = 1.000`、`logo/title FP = 0%`。
- [x] **TODO-03 [07A] 修复 `distractor_tracks` 跨时空误合并逻辑（`providers/erasers.py`）**
  - **方案**：合并 `distractor_tracks` 时要求同时满足时间连续性（如 `fidx - tr["end_frame"] <= max_gap_frames`）且文本相似度达到阈值（如 `text_similarity >= 0.55`），避免不同时间被降级的文本拼成 450 秒长轨迹。
  - **验收**：不再产生跨数百秒且文本不匹配的异常 `scene` 轨迹。
- [x] **TODO-04 [Bench] 沉淀真实科普 PPT/封面/花字混排回归用例（单元测试覆盖）**
  - **方案**：从本类科普片截取代表性片段（含开场大字封面、人物头衔花字、PPT 对比表格+底部字幕同框）加入单元测试（mock/合成 OCR 框测试）及本地 L1/私有验收用例，防止后续回归。

---

### P1 — 工程健壮性、输出规格与长片提速

- [x] **TODO-05 [08 Render] 源码率感知的自适应 VideoToolbox 编码策略（`atoms/render.py` + `cli.py`）**
  - **方案**：`_adaptive_videotoolbox_bitrate()` 接收源视频码率 `src_bitrate_bps`（含经 `07B` 擦除后从 `01_ingest` 透传的原始源码率），按 `clamp(src_bitrate * 1.8, min_floor, resolution_cap)` 计算目标码率；同时在 CLI `ovd render` / `ovd run` 暴露可选 `--bitrate` 参数。
  - **验收**：实测 90s 低码率 720p 源片（`6.62 MB`）经 `07B` 擦除后再渲染，成片体积从 `60.70 MB` 降至 `15.15 MB`，画质无肉眼劣化。
- [x] **TODO-06 [01 Ingest] 兼容网络 MP4 容器音频尾部填充与流偏移（`atoms/ingest.py`）**
  - **方案**：
    1. 核查 `verify_ingest()` 中 `av_duration_drift_ms` 判定：区分“容器自身音频流本就比视频流长（`source_audio_dur - source_video_dur`）”与“FFmpeg 提取引入的新漂移”，前者降级为 `WARN` 并注明容器填充，避免合理源片阻塞 CLI 退出码。
    2. 可选在 `_extract_wav()` 或 `mix()` 中自动参考视频时长做安全对齐记录。
  - **验收**：`ovd ingest` 处理 B 站/YouTube 常见 AAC 填充 MP4 时不再误报 `FAIL` 退出。
- [x] **TODO-07 [Pipeline] 为 `ovd run` 增加 `--resume` 断点续跑与阶段进度日志（`pipeline.py` + `cli.py`）**
  - **方案**：支持 `--resume`（检测各子目录产物 JSON 如 `ingest_result.json` / `separate_result.json` / `transcript.json` / `translation_<lang>.json` / `dub_manifest.json` / `mix_result.json` / `subtitle_masks.json` / `erase_result.json` 完整存在且校验有效时自动跳过）；并在每个原子开始/结束时输出阶段进度与结构化回调（CLI 与 Web Studio 共享）。
  - **验收**：长视频中断或暂停审校后带 `--resume` 可秒级跳过已完成阶段继续执行。
- [ ] **TODO-08 [02 Separate] 纯口播干声自动探测旁路与 `--skip-separate` 选项（`atoms/separate.py` + `pipeline.py` + `cli.py`）**
  - **方案**：
    1. *(已完成)* 在 `ovd run` 与 Studio UI 暴露 `--skip-separate` 手动旁路开关（直接复用 48k 立体声为 vocals、生成等长静音 `bgm.wav`）。
    2. *(待办)* 探索低开销前置检测（如取片中 3–5 个 5s 片段快速抽样运行轻检或人声间隙底噪评估），确认全片无有效 BGM 时提示或自动旁路。
  - **验收**：纯口播 8.5 分钟视频总耗时预计从 `33.5 min` 降至 `~23 min`（节省 ~10 分钟）。
- [x] **TODO-09 [07A Perf] 优化长视频 OCR 扫描速度（`providers/erase_vision.py` + `providers/erasers.py`）**
  - **方案**：
    1. macOS 接入原生 **Apple Vision (`VNRecognizeTextRequest`, ANE/GPU)** 作为 `auto` 默认检测器（`apple_vision`），非 macOS 自动回退 `rapidocr`。
    2. 锁定全球字幕带先验后，边界二分精修仅扫描窄带字幕 ROI，同时消除 RapidOCR 冗余全帧开销。
  - **验收**：实测 720p 科普片 `0..140s` 检测从 `224s` 降至 **`43.9s`（提速 5.1×）**，`tc02 / tc05` 保持 `F1 = 1.000`。

---

### P2 — 质量细节、CLI 完善与评估打磨

- [x] **TODO-10 [CLI] `ovd run` 补全关键参数透传（`cli.py`）**
  - **方案**：在 `ovd run` 中暴露 `--glossary / -g`（支持 YAML/JSON 术语表文件，复用 `ovd translate` 已有解析逻辑）、`--skip-separate`、`--bitrate`、`--resume`。
  - **验收**：用户可通过 `ovd run input.mp4 -g glossary.yaml` 一次性锁定专有名词译法（如 `享界V8: Stelato V8`）。
- [ ] **TODO-11 [03/04/05] 极短句评估口径优化与专有名词热词支持**
  - **方案**：
    1. `05_dub`（`evals/dub_eval.py`）：统计 `speaker_cosine_sim_mean` 时对 `< 1.5s` 的极短片段（如 1–2 个词的过渡句）采用时长加权均值或单独标注，避免超短音频 WeSpeaker 嵌入方差拉偏整片指标。
    2. `04_translate`（`evals/translate_eval.py`）：对 `< 1.2s` 且相邻存在充足静音间隔（如 `> 0.5s`）的极短句，结合可借位窗口评估有效语速比。
    3. `03_transcribe`：规划 `--hotwords` 参数或利用 `07A` 高置信硬字幕文本作为专有名词参考，减少同音字（如“想借V8”→“享界V8”）。
- [ ] **TODO-12 [08 Render] 复杂图文场景 `--box-backdrop` 提示与可选策略**
  - **方案**：当 `07A` 检测到画面存在大量受保护 `scene/title` 文字区域（如 PPT 科普片）时，在日志/报告中建议开启 `--box-backdrop` 增强新字幕对比度并兜底遮盖偶发边缘残余。

---

## 四、建议推进顺序

1. **第一批（先止血画质，P0）**：`TODO-01` → `TODO-02` → `TODO-03` → `TODO-04`（集中改造 `providers/erasers.py`，并用本片 `0–20s` 与 `108–136s` 做前后对比抽帧验收，同时跑全量 `pytest` 与 `tc02/tc05/l1_s08/l1_s09` 回归）。
2. **第二批（工程可用性，P1）**：`TODO-05`（码率与体积）、`TODO-06`（Ingest 容器填充兼容）、`TODO-07`（`--resume` 与进度输出）、`TODO-10`（`ovd run --glossary` 透传）。
3. **第三批（长片提速与精细化，P1/P2）**：`TODO-08`（纯口播分离旁路）、`TODO-09`（07A 扫描提速）、`TODO-11`、`TODO-12`。
