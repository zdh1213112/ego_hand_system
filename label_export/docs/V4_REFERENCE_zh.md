# v4 标签导出参考

[生产启动与签收](../README.md) · [历史实验](LEGACY_EXPERIMENTS_zh.md)

生产配方和实验配方在 `label_export/configs/`，逐指拟合实现位于 `label_export/joint_refit/`。运行时的同步模式、拟合参数和资产摘要记录在 `settings.json`。[配置清单](../configs/) · [逐指拟合](../joint_refit/)

## 单手和双手的导出结果

v4 配方的顶层布尔开关 `wrist_reference_geometry_guard` 控制第 6 步腕部参考帧的几何检查。开启时，先检查原首选帧相对相机 0 的偏轴角和预计横移。偏轴超过 75°、±50 mm 内无根或横移绝对值达到 40 mm 时，程序依原评分检查其它已通过观测门槛的候选。全部几何候选均退化时，保留首选帧的多帧腕点并施加 0 mm 额外横移。发生改选或归零时，每手决策记录在拟合目录的 `review/adaptive_wrist/selection.json` 和最终的 `optimized/review/quality_alerts.json`，字段为 `wrist_reference_geometry`。显式设置 `false` 可使用原选帧流程。

| 录制内容 | 实际执行的流程 | 训练格式标签，相对本次输出目录 |
| --- | --- | --- |
| 双手，各有完整 24 点手套定义 | 自适应双腕、解剖和 MCP 拟合，逐曝光导出，再对训练划分执行 v4 右小指修正和异常样本剔除 | `optimized/labels/`，读取 `optimized/train.jsonl` 和 `optimized/val.jsonl` |
| 仅左手或仅右手 | 同一套 v4 流程，只拟合和导出录到的手。录到右手时执行右小指修正 | `optimized/labels/`，读取 `optimized/train.jsonl` 和 `optimized/val.jsonl` |

新录制的 `auto_fallback` 先尝试陀螺仪同步。达到 `strong` 时保留陀螺仪时钟，否则使用加速度和四机亮斑复核。历史录制 `pair_20261111_191855` 沿用已签收的多模态同步。默认在工作区 `work/<录制名>_labels_<时间>/` 新建输出。可用 `--output /path/to/new-output` 指定位置，加 `--dry-run` 检查输入，中断后用相同配置和输出目录加 `--resume` 继续。

### 两次需要核对的位置

1. **第 06 步腕部参照**。程序用每只录到的手的腕带和原图证据自动选参照。扩大采样后仍缺证据时，停下等待核对，原因在 `fitting/legacy/<录制名>/review/adaptive_wrist/unusable.json`。
2. **最终数据集签收**。打开 `optimized/review/DATASET_REVIEW.md`、整段视频和 `optimized/review/quality_alerts.json`。若 `manual_review_warning` 为 `true`，按报告核对对应手和异常指标。报警只提示复查，标签完整导出。确认后可另行执行 `--publish`。

### v4 分层同步的历史回归

在引入成对开关前的 v4 分层同步验收中，从原片运行同一配置，183304 保留陀螺仪同步，导出 5,014 份。182952 自动切到多模态，导出 14,131 份。两段与各自签收版逐字段一致，左右手解剖检查均为 19/19。更早的 v4 配方另有历史回归记录。[历史回归](../pipeline/VERIFY.md#round24-replay)

## 覆盖签收参数

保留同一入口，按需在所用 JSON 的 `label_pipeline.overrides` 下填写差异。默认 `{}` 使用签收参数。例如 `{"parameters":{"v4":{"fit":{"max_tip_displacement_mm":2.5}}}}` 只修改 v4 的右小指内部指尖预算。旧版单手时序分支的逐指参数放在 `single_hand`，计算批大小等放在 `runtime`。终端逐项打印旧值和新值，`settings.json` 保存最终取值、动态观测权重使用状态和代码摘要。

生产 v4 配方在 JSON 顶层同时开启 `step4_robust_recovery` 和 `mcp_auto_select_on_alert`。要复现双关对照，可复制该配方并将两项都设为 `false`。旧配方中缺省的开关沿用关闭状态。自定义配方也可在 `label_pipeline.overrides.parameters` 设置 MCP 自动选档，若顶层同时声明该项，两处取值须一致。

第 4 步稳健恢复根据每手通过率、拟合残差和双手共同帧尝试补做有界标定。选择依据写入第 4 步的 `bounded/recovery_decision.json`。

MCP 候选档为 0.0、1.5 和 3.0 mm，初始档为左手 1.5 mm、右手 3.0 mm。只有生产质量检查报警的手才用同一份第 7 步产物补算其余两档。先按解剖通过项和工作相机亮斑、NOKOV 残差选档，再用独立留出相机复核。证据不足或退化时回退默认档，标记人工复核。最终标签仍从 `optimized/` 读取，选档和复核记录在 `optimized/review/mcp_auto_select.json`。

## 换机器后需要的输入

- 在仓库旁检出 `nokov_ego_hand_validation`，在本仓库 `output/dependencies/nvdiffrast_runtime/` 安装原生光栅器。标定工具位于 `label_export/pipeline/calibration/`，训练读取器位于 `training/`。使用 `ego-hand` 环境，或设置 `EGO_NATIVE_PYTHON` 指向该环境的 Python。双手拟合使用 CUDA。拟合和训练读取所用的 MANO 模型必须匹配。[依赖和默认参数](../pipeline/defaults.yaml)
- 一个录制目录含一个 `EGO*/part0001/` 和一个 `session*/nokov/`。支持四机 MCAP，也支持四路原始 MP4、对应 PTS 及 IMU CSV。保留该次录制的相机标定、NOKOV 刚体、手部骨架、marker 和手套描述。配置自带 11 月 9 日设备安装初值，重新安装设备后在 JSON 的 `label_pipeline.seed_alignment` 指定新的初值。
- 正式 v4 配方使用 SDK 骨链、NOKOV marker 和相机亮斑佐证，动态 WiLoR 权重为未使用。需要复跑旧流程时，将配置换成 `label_export/configs/native_nokov_v4_legacy_wilor.json`。旧配方的双手路径按 `observation_weights` 读取观测权重，也可传入本段已生成的 `--wilor-observations /path/to/native_wilor.npz`。[旧版回退配置](../configs/native_nokov_v4_legacy_wilor.json)

## v4 执行哪些优化

| 阶段 | 处理 |
| --- | --- |
| 01–03 | 转存或直接读取四路原图，用 IMU 和 NOKOV 刚体同步，双手 marker 对齐后进行四机空间标定。 |
| 04–05 | 按本段标定手形和表面挂点，修正无名指背侧挂点。每指至少 3 个实测点，关节限位权重为 0.05。结合 SDK 骨链、可见轮廓和连续曝光约束指节方向、反折及快速动作。 |
| 06–07 | 左右手分别用三个同名腕带球、原图亮点和指尖位移自动选外旋参照。腕带与手掌分别拟合，五个指尖受位移约束，名义预算为 3.5 mm。指甲 marker 对应网格表面挂点。结合解剖先验修整拇指和四指的远端弯折。若腕部观测不足，原因写入 `review/adaptive_wrist/unusable.json`。 |
| 08 | 在三维手掌坐标系中调整食、中、无名、小指 MCP，默认左手向外 1.5 mm、右手 3.0 mm。对指尖与指节角度逐指检查，历史 `group_009` 有独立签收参数。 |
| 09–12 | 按手和曝光筛选表面残差、遮挡及孤立姿态，导出四机原图、MANO 参数、21 个三维关节与 778 个顶点。按录制时间留出末段约 10% 验证，核对训练读取器和鱼眼投影。中间签收页位于 `fitting/legacy/<录制名>/review/`。 |
| v4 训练标签 | 在训练时段用指甲与远端 marker 修正右小指 PIP/DIP，以多视角实拍亮点或两种 NOKOV 配准复核，约束内部指尖位移在 3 mm 内。逐曝光复核异常训练姿势的 SDK 与实拍亮斑证据，沿用原验证姿态。重算 MANO 几何和 KB 投影，读取最终 NPY 生成预览。 |

实际求解参数与历史签收核验随代码提供。[逐阶段运行说明](../pipeline/README.md) · [默认参数](../pipeline/defaults.yaml) · [五段历史回归](../pipeline/VERIFY.md)

## 查看、签收和取用 v4 结果

| 要看什么 | 相对输出目录 |
| --- | --- |
| 本次配置及自动判定分支 | `settings.json`、`recording.yaml` |
| 左右腕参照与测量依据 | `fitting/legacy/<录制名>/review/WRIST_REVIEW.md` |
| **最终 v4 整段视频及验收页** | `optimized/review/camera0_full.mp4`、`optimized/review/DATASET_REVIEW.md` |
| MCP 初始及最终档位、触发原因与补跑次数 | `optimized/review/mcp_auto_select.json` |
| 最终训练与验证清单、逐曝光标签 | `optimized/train.jsonl`、`optimized/val.jsonl`、`optimized/labels/` |
| 表面拟合、指尖保护、留出亮斑、解剖与曝光覆盖报警 | `optimized/review/quality_alerts.json` |
| 修正、剔除、划分数量，最终文件摘要 | `optimized/review/dataset_targets.json`、`optimized/rejected.jsonl`、`optimized/export_sha256.csv` |
| MANO 回算、KB 重投影和训练读取 | `optimized/geometry_check.log`、`optimized/dataset_profile.json`、`optimized/loader_check.json` |

最终视频保留相机 0 的原始时间轴，用训练文件的 `joints_3d + trans` 和鱼眼参数投影 21 个关节。训练格式的 `joints_2d` 保存 778 个网格顶点的投影。审核通过后，在 `optimized/review/dataset_signoff.json` 将 `approved` 改为 `true`，保留生成的 SHA。用原命令指定同一 `--output` 并追加 `--publish`，可在 `published/` 取得已签收的清单。发布会复核视频、索引、标签和图片摘要。目录之间复用了符号链接，搬到其他机器时要连同链接目标复制，或在复制时展开链接。

历史九段 v4 数据集可从 `/path/to/wilor_training/datasets/glove_trainset_20261123_v4/` 取用，共 101,446 份训练样本、11,933 份验证样本。对新录制始终以本次运行的划分和样本数为准。

详细原理和参数见 [完整说明](../../docs/EGO_NOKOV_NATIVE_LABEL_PIPELINE_zh.md)。
