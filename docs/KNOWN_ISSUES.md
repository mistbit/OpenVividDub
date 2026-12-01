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

## 4. Atom `04_translate`（上下文与时长感知口语翻译）

| 编号 | 级别 | 现象 / 问题描述 | 实测数据 | 后续计划 |
| :--- | :---: | :--- | :--- | :--- |
| **TRN-01** | 高（环境） | **API 中转站透明 PII 人名脱敏**：当前测试中转站（`magpie.5111online.uk`）在代理层对中文人名做透明脱敏/还原（如把 `乔宝云` 替换为随机哈希 `avnrrc26` 发给上游 LLM，返回时再还原回 `乔宝云`）。上游模型实际看不到汉字人名，只能原样回显占位符，导致英文译文中残留中文人名；且同一代理做跨家族评委时会把中英两侧分别哈希成不同占位符，造成误扣分。 | `tc03` & `l1_s04` `seg_0002`（`乔宝云`）触发 `empty_or_untranslated_count=1`（`WARN`），但其余 46/48 句 100% 干净；`Kimi-K3` MQM 仍达 `84.0–92.5` (`PASS`) | 1) 生产短剧配音（含大量中文角色名）建议使用直连官方 API（DeepSeek / OpenAI / Anthropic / Moonshot）或不开启 PII 替换的网关；2) 后续可评估增加可选本地 `pypinyin` 残余人名后处理兜底开关。 |
| **TRN-02** | 中 | **中文无主语句（Pro-drop）指代偶发偏差**：单句无画面上下文时，短剧高情绪无主语台词（如 `必须留下，他要是走了，我也不干了`）在极低概率下可能把前半句省略主语误判为 `You` 而非 `He`。 | 强化 Prompt 规则后两轮中 1 次准确（`He has to stay`）、1 次漂移（`You`），`tc04` 总 MQM `87.0–89.0` (`PASS`) | 1) 后续接入完整连续剧多集剧本/角色关系表与画面关键帧上下文；2) 对高情绪短剧可在配置中切换更强旗舰推理模型（如 DeepSeek-R1/V4 旗舰或 Kimi-K3）。 |
| **TRN-03** | 低 | **极慢原声窗口英文偏短（Duration Underfill）**：当中文原声语速极慢（如 `tc03` `seg_0004` 19 个汉字占 `9.31s`，英文 `0.43x`）时，忠实直译的英文天然短于原声时长。 | `tc03` `seg_0004` `speed_ratio = 0.43x`（不超速，但 Kimi-K3 提示口型留白偏长） | 下游 Atom `05_dub` / `06_mix` 遇到 `<0.85x` 的长窗口应保持自然语速并前后居中留白/贴合原声停顿，绝不强行放慢拉长到失真。 |
| **TRN-04** | 低 | **跨家族裁判模型选型**：纯代码优化快速模型（如 `grok-4.7-build-fast`）对中文细微语义与拼音音译的评判稳定性不如中英双语旗舰模型。 | 改用跨家族双语模型 `river/moonshotai/Kimi-K3` 做 GEMBA-MQM 裁判后，报错精准定位到“新生态漏译”“笃定语气弱化”等真实语义细节 | 默认推荐中英双语跨家族裁判（如 `Kimi-K3` / `GLM-5.3` / `Claude` / `GPT` 评 `DeepSeek`），并保留 `OVD_JUDGE_LLM_MODEL` 可配置。 |

---

## 5. Atom `05_dub`（零样本跨语种音色克隆配音）

| 编号 | 级别 | 现象 / 问题描述 | 实测数据 | 后续计划 |
| :--- | :---: | :--- | :--- | :--- |
| **DUB-01** | 高（短剧） | **本地开源模型短剧情绪爆发力不足**：`Qwen3-TTS-12Hz-1.7B-Base-8bit`（`x-vector` 模式）在知识口播（`tc01`/`tc02`）与多人清晰对话（`tc03`）上口音纯正、发音清晰且声纹相似度达标（`SIM 0.67–0.73`），但仅支持静态音色向量、不支持逐句情绪指令，面对高情绪短剧台词（怒斥/急促反问/哭腔）语调偏平稳播客感。 | `tc01` `SIM=0.671`、`tc02` `WER=0.0%`、`tc03` 3 人 `SIM=0.728`、`tc04` `WER=2.5%`；但 `tc04` 实听情绪张力弱于原声 | 知识口播默认使用免费本地 `qwen3_mlx`；商业短剧建议接入支持 `voice_clone + emotion + speed` 的商业 API（首选 **MiniMax Speech-2.6-HD** 或 **Fish Audio S1**，预留 `DUBBER_REGISTRY` 一行热插拔）。 |
| **DUB-02** | 中 | **本地 `Qwen3-TTS-Base` 暂无原生 `speed` 控速参数**：`mlx-audio` 的 `qwen3_tts` 当前 `speed` 参数未生效，短剧快节奏台词在自然朗读下容易超出原时间窗 `1.3x–1.5x`，给下游 `06_mix` 的 `librubberband` 带来变速压力。 | `tc03` `duration_ratio_p95 = 1.516x`、`tc04` `1.417x`（知识口播 `tc02` `0.85x`、`tc01` 经 Atom 04 控长后可压到 `~1.15x`） | 1) 商业短剧切换带精确 `speed` 参数的 MiniMax / Fish Audio API；2) 下游 `06_mix` 优先利用句间静音借位（pause borrowing）+ `<=1.20x` 无损变速兜底。 |
| **DUB-03** | 中 | **`Qwen3-TTS ICL` 模式对参考音底噪高度敏感**：`qwen3_mlx_icl` 虽可将清晰人声跨语种 `SIM` 从 `0.67` 提升到 `0.756`，但会带入轻微中式英语口音；且参考音若含未分离背景音乐或截断不干净，会把配乐甚至残留中文字直接克隆到英文开头。 | `tc04` 原始未分离音频下 `ICL` 开头出现幻觉配乐与残留中文字；同条件下 `x-vector` 100% 干净零串扰 | 默认锁定 `x-vector`（`qwen3_mlx`）；`qwen3_mlx_icl` 仅作为可选配置，要求前置必须经过 Atom `02_separate` 纯净分离。 |
| **DUB-04** | 低 | **`Chatterbox-Turbo-8bit` 跨语种音色退化 & `tc04` 真值说话人标签复用**：`Chatterbox-Turbo` 虽速度极快（~3.4x 实时）且时长拟合极好（`1.04x–1.17x`），但中→英跨语种 `SIM` 仅 `0.43–0.53`、发音抖动（`tc03` `WER=13.08%`），已淘汰并清理权重。另 `tc04` 基准由 8 段不同 CH-SIMS 电影剪辑拼成、标签交替复用 `SPEAKER_00/01` 且未做 BGM 分离，导致其独立 `SIM` 指标失真。 | `chatterbox_mlx`: `tc01 SIM=0.433`、`tc03 SIM=0.527 / WER=13.08%` | 本地默认保留 `qwen3_mlx`；后续跑 `tc04` 音色评估时应串联 `02_separate -> 03_transcribe -> 04_translate -> 05_dub` 以避免多片源标签混拼。 |

---

## 6. 尚未开发与待验收环节（Upcoming Atoms）

- **Atom `05_dub`（可选商业升级）**：若需短剧级情绪爆发力与精准控速，可立即补充 `MiniMaxDubber` / `FishAudioDubber` 接入 `DUBBER_REGISTRY` 做同场回归对比。
- **Atom `06_mix`**（下一步）：`librubberband`（`<= 1.20x` + 静音借位对齐）、BGM 自动压低（sidechain ducking）、EBU R128 `-14 LUFS` 响度与 `-1.0 dBTP` 真峰值母带混音。
- **Atom `07_erase` / `08_render`**：待按原子顺序逐个实现并接入现有自动化评测器验收。
