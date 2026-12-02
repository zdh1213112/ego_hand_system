# 从 EGO 和 NOKOV 录制导出手部标签

将 EGO 四目原图与 NOKOV 动捕对齐，为录到的每只手拟合 MANO 模型，输出逐曝光训练标签、训练与验证清单，以及原图叠加视频。

## 启动生产导出

在仓库根目录运行，通过 `--optimization-config` 指定 v4 生产配方。省略该参数会运行历史原生基线。[生产配方](configs/native_nokov_v4.json) · [导出入口](export.sh)

**已配对录制**的目录内应各有一个 `EGO*/part0001/` 和 `session*/nokov/`。

```bash
bash label_export/export.sh \
  --recording /path/to/recording \
  --optimization-config label_export/configs/native_nokov_v4.json \
  --output /path/to/output
```

五项提速和 MCP 策略都在同一份生产配方里。文件中的 `_comments` 是中文说明，实际开关在它外面。按需要修改以下值，导出命令相同。

- **日常默认**　保留五项提速为 `false`，MCP 策略为 `"legacy"`。
- **启用验收过的五项提速**　保持 `fast_exact_pipeline` 为 `true`，把 `fast_exact` 内的 `contour_mask_archive`、`dense_mask_inputs` 和顶层的 `parallel_hand_camera_fit`、`compact_fit_candidates`、`review_media_on_demand` 都设为 `true`。两次 900 帧窗口验收使用的是 `"legacy"`。
- **MCP 优先 0 mm**　保持 `mcp_auto_select_on_alert` 为 `true`，将 `mcp_auto_select_policy` 从 `"legacy"` 改成 `"0mm_first"`。两只手都会从 0 mm 开始，报警时再比较其他候选档位。该策略可独立于提速开关设置。

改完可先在命令末尾加 `--dry-run` 检查输入和配置。实际使用新设置导出时，请指定新的输出目录。

这条命令每 2 秒在终端同一行刷新步骤、当前环节和已用时间，普通日志保留在上方。标定扫描、腕带分批拟合和掌指约束拟合会显示当前子任务的完成量与百分比，例如 `约束拟合 108/246 姿态（44%）`。逐曝光写标签时显示已写份数，其余环节按实际记录显示。查看已经在跑的导出，可以在另一终端运行以下命令，每 3 秒刷新一次。

```bash
/usr/bin/python3 label_export/export_progress.py --watch /path/to/output
```

**两台设备分别存放**时，用同一次录制的 EGO 目录和 NOKOV 目录启动。

```bash
bash label_export/export.sh \
  --ego /path/to/EGO-recording \
  --nokov /path/to/session/nokov \
  --optimization-config label_export/configs/native_nokov_v4.json \
  --output /path/to/output
```

| 常用参数 | 何时使用 |
| --- | --- |
| `--output DIR` | 首次导出指定新目录。省略时写入仓库旁的 `work/<录制名>_labels_<时间>/`。 |
| `--dry-run` | 先核对输入、资产和实际执行分支。 |
| `--resume` | 中断后沿用原输入、配置及同一个 `--output DIR` 继续。 |
| `--publish` | 人工签收后，用原命令和同一个 `--output DIR` 发布清单。 |

## 输入与配置

每次处理一个 `part0001` 分段。EGO 端提供四机 MCAP，或四路原始 MP4、各路 PTS 和 IMU CSV，并保留本段相机标定。
NOKOV 端提供刚体、骨架、marker 及手套描述。程序从 24 点手套定义识别左手、右手或双手。

| 场景 | 要调整的位置 |
| --- | --- |
| 换机器部署 | 准备 `ego-hand` 环境、匹配的 MANO 资产、CUDA、原生光栅器与相邻依赖仓库，可用 `EGO_NATIVE_PYTHON` 指定解释器。 |
| 重新安装设备 | 用 `--seed-alignment /path/to/alignment.json` 提供新安装标定，或更新自定义配方的 `label_pipeline.seed_alignment`。 |
| 更换手套或 marker 贴法 | 在自定义配方的 `label_pipeline.marker_placement` 指向对应贴点文件。同一副手套保持贴法时，换人可沿用配置。 |
| 临时覆写或回退 | 复制生产配方，在 `label_pipeline.overrides` 填写差异。复跑旧版 WiLoR 流程时显式传入回滚配方。 |

复制生产配方时，保留相对资源文件的目录关系，或改用可解析的路径。[参数与依赖详解](docs/V4_REFERENCE_zh.md) · [旧版 WiLoR 回滚配方](configs/native_nokov_v4_legacy_wilor.json)

## 当前 v2 生产默认与验证范围

- 双手窗口可在优化配置中显式设置 `fast_exact_pipeline=true` 和 `fast_exact.contour_mask_archive=true`。该开关默认关闭。开启时第 4 步用 `contours/masks.npz` 保存原分辨率二值掩码，选帧直接读取归档，并按图像并行计算质量指标。
- 双手窗口可显式设置 `fast_exact_pipeline=true` 和 `fast_exact.dense_mask_inputs=true`，让第 4 步稠密求解里的二次拟合复用同一视图的静态掩码目标和相机标定张量。该开关默认关闭。
- 确定性轮廓和已签收的无损提速默认开启。标签拟合使用 SDK 骨链、NOKOV 标记点和实拍亮斑，保留静态姿态先验，动态 WiLoR 权重读取为零。
- `auto_fallback` 先做陀螺仪同步，达到 `strong` 即采用，否则由加速度和四机亮斑复核。多段录制中两种同步口径相差约 8 ms，绝对时序精度仍缺独立物理时钟验证。
- 单手和双手共用 v4，每只手分别拟合、导出和检查。质量报警列出具体手别和指标，供签收时复核。
- 第 4 步稳健恢复和报警后 MCP 自动选档成对开启。第 4 步可恢复有效帧；报警的手会重算候选 MCP 档，并由独立留出相机复核。

双开且实际触发的端到端路径目前只在 `182446` 验证过。平均过伸率左手从 2.04% 升至 2.99%，右手从 2.39% 升至 3.00%，主要集中在新增难姿态；两手全段和新增子集均通过 19/19 项解剖检查，新增曝光视频经人工复核。
第 12 步共有独立留出左 8 帧、右 5 帧，低于 12 帧门槛，双方整机位留出的补充比较中差值的 95% 置信区间包含 0。
对照录制 `183304` 未触发补跑，5,014 份标签与签收版逐字段一致，关节最大三维差为 0.000000 mm。

## 跑完核对三处，再签收

以下位置相对本次 `--output` 目录。

1. **质量报警**　打开 `optimized/review/quality_alerts.json`，按手查看表面拟合、留出亮斑、解剖和曝光覆盖；有报警时核对对应指标。
2. **MCP 选档**　打开 `optimized/review/mcp_auto_select.json`，检查触发原因、补跑次数、最终档位和人工复核原因。
3. **原图与签收页**　查看 `optimized/review/camera0_full.mp4` 和 `optimized/review/DATASET_REVIEW.md`，在原始时间轴抽查新增、遮挡和快速动作帧。

复核通过后，在 `optimized/review/dataset_signoff.json` 中将 `approved` 改为 `true`，保留生成的 SHA。
用原命令追加 `--publish`。发布会复核视频、索引、标签和原图摘要，签收清单位于 `published/`。
训练数据位于 `optimized/train.jsonl`、`optimized/val.jsonl` 和 `optimized/labels/`；迁移数据时需一并复制符号链接目标。

## 详细与历史文档

| 要查什么 | 文档 |
| --- | --- |
| v4 的 01–12 步、开关与参数、安装依赖、结果文件 | [v4 导出参考](docs/V4_REFERENCE_zh.md) |
| 原生基线、逐指拟合、24 点手型与 SDK 对照实验 | [历史实验与命令](docs/LEGACY_EXPERIMENTS_zh.md) |
| 原始录制、同步、标定和 MANO 标签原理 | [EGO 与 NOKOV 原生流程](../docs/EGO_NOKOV_NATIVE_LABEL_PIPELINE_zh.md) |
| 分阶段运行、完整导出与签收 | [管线操作说明](pipeline/README.md) |
| 历史签收数据与回归范围 | [回归验证记录](pipeline/VERIFY.md) |

### 用原片短窗口验证导出

签收版 SDK + 光学流程接受 `--sync-range START:END`。例如 `--sync-range 449:1349` 处理原始同步帧 449 至 1348。省略参数时处理整段。同步编号、相机曝光时间、标定采样步长和时间块都沿用原录制。

第 1–3 步使用完整原片。已有同一录制的导出时，可加 `--preparation-source /path/to/previous-export`，将 `--output` 指向新目录。入口核对原片指纹、同步方式、准备程序和三步回执，复用转换、对时与标定结果。拟合、选档、划分和 v4 校验均在新窗口上进行。保留缓存来源目录，以便复用其中的视频与标定文件。

窗口中的标签按原始 `sync_index` 标识。内部 `sequence.npz` 保留可用原始同步编号直接索引的时间轴，`sync_count` 是源录制的同步帧数。窗口外的 `pose_valid` 均为假。统计窗口规模用 `settings.json` 的 `sync_range`，统计实际导出的曝光用最终 `index.jsonl`。

### 导出抽帧与第 12 步分层抽查

签收版 v4 的优化 JSON 接受两个独立选项。省略两项时使用原来的全帧导出和第 12 步深查。

- `"export_frame_selection": {"mode":"stride","stride":3}` 按原始同步帧号取 3 的倍数。也可以指定 `{"mode":"motion","threshold_px":5}`。每个机位和物理手分别追踪原图中 21 个 MANO 关节，只要任一关节相对上一次保留曝光移动至少 5 像素，就保留这次曝光。每条轨迹断档后的第一次曝光也会保留。`{"mode":"off"}` 关闭抽帧。
- `"step12_stratified_check":true` 在训练和验证中分别按时间每 10 个有效同步帧抽取 1 个，并加入异常帧与原始轨迹缺口两端的可用帧。同一同步帧所有已导出的双手和机位进入同一份 `step12_deep_check.jsonl`。索引、帧关联、文件数、时间划分始终全查。启用开关时，v4 逐份执行几何、MANO 及训练读取检查，记录实际校验数。
- 在签收版 v4 配置中设置 `"review_media_on_demand": true`，可按需生成复核媒体，默认关闭。第 6、12 步继续生成像素审计和几何证据，最终 v4 保留全量几何与 MANO 复算，并完成报警与选档。仅开启此选项时，真实训练读取沿用原有抽样。轮廓标定及 motion 阶段只保存原片路径、帧号、JPEG 质量和曝光名的小型 SQLite 索引。选帧和几何读图按需从原片取帧，在内存按原质量编码和解码。最终训练图直接保存对应的 JPEG 字节。第 4 步拟合轨迹直接传给随后阶段。运行 `python label_export/render_review_media.py <导出目录>` 可生成 `optimized/review/on_demand/`，内含三支复核视频、腕点与最终图板、四机叠图、最终 HTML viewer 及文件 SHA 清单。逐字节复现 MP4 需使用与导出相同的 FFmpeg 和 libx264。续跑省略该选项时沿用原导出的模式。

切分点来自抽帧前的有效同步帧。v4 小指修正使用全帧训练姿态和原曝光图像，报警、解剖审计与自动选档使用全帧证据。`summary.json` 的 `export_frame_selection.by_hand_camera` 记录通过质量筛选后各手、各机位的保留数和删除数。

需要在第 6 步签收前查看腕点时，可运行 `python label_export/render_review_media.py --wrist <fitting/legacy/录制名> <新的复核目录>`。关键帧复核沿用 `python label_export/pipeline/calibration/keyframe_calibration/build_gallery.py --selection <原始 selection.json> --output <新的复核目录>`。

若要查看第 4 步被略过的 contour 拟合，请运行 `python label_export/joint_refit/export.py --context <optimized_stride4/context.json> --source <contour/final> --review-output <新的复核目录>`。第 5 步 motion 的旧版浏览器可运行 `python label_export/pipeline/calibration/marker_placement/build_label_viewer.py --dataset <motion/final/export/merged> --output <新的复核目录> --standalone`，该命令通过帧号索引在指定复核目录重建 JPEG。

### 第 7、8 步并行拟合和候选轨迹

在签收版 v4 配置中设置 `"parallel_hand_camera_fit": true`，可并行拟合左右手的腕带、解剖与掌指关节。第 7 步采用物理观测时，各机位分别解码和检测亮斑，按相机编号合并。空闲显存至少达到显卡容量的一半且不低于 4 GiB 时，双手 GPU 拟合可以同时启动。其余情况下沿用单进程 GPU 拟合，机位观测仍可并行。省略选项时串行执行。

设置 `"compact_fit_candidates": true`，可免压缩写入中间的腕带、解剖和掌指候选轨迹，并在最后一次使用后清理。第 9 步光学检查和最终导出仍可读取各自所需的轨迹字段。此选项默认关闭。
