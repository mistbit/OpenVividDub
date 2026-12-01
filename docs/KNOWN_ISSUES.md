# OpenVividDub 已知问题、边界与优化清单（Known Issues & Backlog）

> 持续维护文档：记录每个原子能力在基准实测中暴露的真实问题、上游依赖坑、数据集局限与待优化项，避免遗忘，并在后续迭代中逐项销号。

---

## 1. 全局环境与资源（Environment & Storage）

| 编号 | 模块 | 现象 / 问题描述 | 当前处置 | 后续计划 |
| :--- | :--- | :--- | :--- | :--- |
| **ENV-01** | 磁盘空间 | Apple M2 宿主机 `/` 剩余约 `16 GiB`（基准数据集 `6.6 GB` + HF 模型缓存 `5.0 GB` + 分离模型缓存 `3.0 GB`）。后续下载 `Qwen3-TTS` 等模型需持续控制缓存体积。 | 每次基准跑完自动清理旧 `work/bench/*` 临时 WAV。 | 视需要清理未选为默认的缓存权重（如 `vocals_mel_band_roformer.*` 1.7 GB、`whisper-large-v3-turbo` 1.6 GB）；增加 `ovd cache clean` 子命令。 |
| **ENV-02** | 网络波动 | 直连 GitHub Releases / HuggingFace 偶尔出现 TLS `SSLEOFError` 或 TCP 限速断流。 | 在分离器加载中增加自动重试；大模型支持 `curl -C -` 断点续传。 | 后续统一封装模型下载器支持断点续传与镜像回退。 |
| **ENV-03** | 上游提示日志 | `pyannote-audio==4.1.1` 加载 `speaker-diarization-3.1` 时，会先尝试请求未授权的 `speaker-diarization-community-1/plda/xvec_transform.npz`，在 stderr 打印一次告警提示，随后回退至已授权的 `3.1` 配置正常运行。 | 已实现非 VBx 配置直载兜底，功能与指标不受影响。 | 如用户在 HuggingFace 免费勾选同意 `pyannote/speaker-diarization-community-1` 协议，可消除告警并解锁 Pyannote 4 VBx+PLDA 聚类。 |

---

## 2. Atom `02_separate`（人声与背景音分离）

| 编号 | 级别 | 现象 / 问题描述 | 实测数据 | 后续计划 |
| :--- | :---: | :--- | :--- | :--- |
| **SEP-01** | 中 | **强混响 / 户外宽带粉噪场景（`l1_s07`）**：`bs_roformer` 为音乐/人声分离模型，不做去混响；在三抽头室内混响 + 粉噪下无去混响理论上限为 `9.47 dB`。 | `vocals_si_sdr_db = 8.49 dB`（`WARN`），`bgm = 4.38 dB` | 新增可选二阶段精修开关 `--dereverb`（接入 `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` / `denoise_mel_band_roformer_aufr33`），尤其用于提纯 `speaker_ref` 音色样本。 |
| **SEP-02** | 低 | **极轻 BGM 场景（`tc02`，BGM 比人声低 `12.9 dB`）**：单头相减模型（`bgm = mix - vocals`）会将 `0.48%` 的人声相位残差落入极轻 BGM，将 `bgm_si_sdr_db` 物理封顶在 `~10.5 dB`。 | `vocals = 23.36 dB` (`PASS`)，`bgm = 10.16 dB` (`WARN`，人声带泄漏率 `0.0006` 与真值一致) | 后续可 A/B 评测双头模型 `melband_roformer_instvox_duality_v2` 或 `bs_roformer_vocals_gabox`，及 `bleed_suppressor_v1`。 |
| **SEP-03** | 中 | **影视拟音 / 音效（SFX）保留**：2 轨音乐分离模型可能把短剧里的耳光、拍桌、关门、尖叫等非音乐 SFX 误归入人声轨清除。 | 待全链路短剧成片听感验证 | 后续按需扩展 3 轨分离（`Speech / Music / SFX`，如 Bandit / AudioSep）。 |
| **SEP-04** | 低 | **超长视频内存保护 & 纯口播提速**：当前对 1–2 小时电影未默认启用分块流式分离；纯干声无 BGM 视频仍执行完整 RoFormer 推理。 | 5 分钟以内音频在 16GB M2 上稳定运行 | 为超长音频启用 `chunk_duration=180`；增加前置 BGM 能量检测旁路。 |

---

## 3. Atom `03_transcribe`（语音转写 + 说话人分离 + 参考音频提取）

| 编号 | 级别 | 现象 / 问题描述 | 实测数据 | 后续计划 |
| :--- | :---: | :--- | :--- | :--- |
| **ASR-01** | 中 | **中文口语数字 vs 阿拉伯数字 ITN 差异**：`Qwen3-ASR` 倾向输出汉字数字（`两千`/`一千`/`八`/`三十`），而 FLEURS 等真值含阿拉伯数字（`2000`/`1000`/`8`/`30`），导致表观 CER 偏高 `2–3%`。 | `tc01` 表观 `7.89%`（语义准确度 ~`96.7%`）；`l1_s03` 表观 `4.62%`（语义 ~`97.5%`） | 在 `transcribe_eval.py` 增加可选的中文数字归一化指标（同时保留原始严格 CER 以便回归），或在 `Qwen3-ASR` 验证 ITN 规范化提示词。 |
| **ASR-02** | 中 | **冷门外国译名 / 生僻角色名同音字**：纯声学转写对罕见音译人名（如 `克洛克·埃伦斯特拉尔`）偶发同音字偏差。 | `tc01` 出现 `克罗克·艾伦斯特尔` | 1) CLI 暴露 `--hotwords` 传入短剧角色名/术语表给 `Qwen3-ASR`；2) 在 Atom `04_translate` 利用 LLM 全局上下文自动纠偏同音字。 |
| **ASR-03** | 中 | **极端远场混响 + 多人叠声（AliMeeting `l2_s04`）**：8 米远场会议室录音的叠声与口语填充词（`嗯/呃`）识别仍有难度。 | `qwen3_asr` CER `20.41%`（已比 Whisper-Turbo 的 `40.83%` 腰斩）；说话人混淆 `0.00%`，`4/4` 精准 | 1) 结合 **SEP-01** 去混响预处理验证收益；2) 后续可补接云端高精度 ASR（AssemblyAI / 阿里云 FunASR 云端版）作为恶劣录音兜底。 |
| **ASR-04** | 低 | **AliMeeting 基准 RTTM 粒度局限**：`l2_s04_alimeeting_real` 的真值源自 `eval_all.jsonl`，将 1 秒插话（如“嗯/是吧”）标在整段 15 秒父窗口上，导致表观 `DER miss` 虚高（`37.9%`），无法反映真实毫秒级边界精度。 | `l2_s04` 混淆率 `0.00%`、虚警 `1.13%`、`4/4` 精准，但总 DER 显示 `39.01%` | 后续可从 AliMeeting 原始 Praat TextGrid 解析精确毫秒级单句边界替换 `l2_s04` 真值 RTTM。 |
| **ASR-05** | 低 | **高动态多角色短剧（>5 人且单人仅说 1 句 <2s）**：自适应 WeSpeaker 锚点聚类要求锚点片段 `>= 2.0s` 且聚类累计时长 `>= 2.5s`，极短龙套角色可能被并入最相近主角色。 | 3 人/4 人短剧均 `100%` 精准（`3/3`、`4/4`，混淆 `0.00%–0.07%`） | 后续按真实长短剧测试反馈，视需要支持 `min_cluster_dur_sec` 配置化或结合画面人脸/声纹联合聚类。 |

---

## 4. 尚未开发与待验收环节（Upcoming Atoms）

- **Atom `04_translate`**（下一步）：需重点验证中→英口语化、短剧情绪保留、术语表一致性，以及严格遵守目标时长 CPS 预算（避免下游 `06_mix` 被迫 `>1.2x` 鬼畜加速）。
- **Atom `05_dub`**：需实测本地 `Qwen3-TTS` 克隆英文的音色相似度（`SIM >= 0.72`）、回译 `WER <= 8%` 与情绪还原度，并据此决定是否接入云端 MiniMax / Fish Audio / ElevenLabs。
- **Atom `06_mix` / `07_erase` / `08_render`**：待按原子顺序逐个实现并接入现有 8 维自动化评测器验收。
