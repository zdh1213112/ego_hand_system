# 原生基线与历史标签实验

以下命令从仓库根目录运行。日常训练标签使用[生产 v4 配方](../README.md)。原生基线示例省略 `--optimization-config`，其余实验各自指定配方或脚本。

## 原生基线导出

在仓库根目录运行，替换为要处理的录制目录。目录内应有一个 `EGO*` 和一个 `session*/nokov`。

```bash
cd /path/to/ego_hand_system

bash label_export/export.sh \
  --recording /path/to/recordings/pair_20261111_192916
```

自动执行：标准化 → 时间同步 → 双手对齐 → 四目空间校准 → 默认 MANO 拟合 → 四路原图标签 → 检查 → 四路视频。

默认不开启 MANO 联合优化。输出自动保存到 `EGO_glove/work/录制名_native_时间/`，终端会打印标签和视频的完整路径：

- 标签：`baseline/export/merged/`
- 视频：`baseline/export/videos/`
- 日志：`logs/`

## 单独运行逐指或时序拟合

在上面的命令后加 `--optimization-config label_export/configs/native_nokov_articulation.json` 可启用实测 marker 与 SDK 指骨共同约束的逐指拟合。历史实验使用 `label_export/configs/native_joint_refit.json`。两种配置均记录在输出目录的 `settings.json` 中。

```bash
cd /path/to/ego_hand_system

bash label_export/export.sh \
  --recording /path/to/recordings/pair_20261111_191855 \
  --optimization-config label_export/configs/native_nokov_articulation.json
```

连续动作可在同一条命令中使用 `--optimization-config label_export/configs/native_nokov_temporal.json`。该配置用连续三帧的实测手套点和 SDK 指骨约束指间关节，同时固定每帧已有的腕点和手型。时间戳中断、漏帧和缺失的观测会截断相应的时序约束。五段录制的额外快速弯指样例经过原图亮点、原生 WiLoR 和关节范围核对，收录在本次数据集。

单手、双手录制都可以，程序会自动识别录到了哪只手。配置里的 `placement` 指向 `label_export/configs/glove_marker_placement.json`，它只写了每个 marker 贴在哪一节手指、哪一面（手背），不含尺寸。所以同一副手套、同样的贴法，换人不用改；手套或贴法变了，才需要新的贴点文件和配置。手型、marker 贴点和腕根偏移在这段录制自己的数据上标定，不沿用其他录制的结果。基线结果照常生成，优化结果放在 `optimized/` 下。轮廓提取和图像对齐用多个 CPU 进程并行，默认最多 16 个，可在 `run_joint_refit_recording.py` 里用 `--workers` 调整。

跑完后终端会打印这些路径：

| 内容 | 位置（相对输出目录） |
| --- | --- |
| 训练用标签 | `optimized/dense/fit/final/export/merged/` |
| 标签查看器 | `optimized/dense/fit/final/export/viewer/index.html`，用浏览器直接打开 |
| 每帧验收结果 | `optimized/dense/fit/summary.json`，剔除清单在 `{left,right}_rejected.json` |
| 原图核对 | `optimized/dense/fit/final/export/image_evidence_check.json` |
| 运行设置 | `settings.json`，记录本次是基线还是优化，以及用的配置 |

自动剔除规则：每只手每个时刻，对齐没能用图像修正的、20 个手指 marker 加手背 HandOffset 合计少于 19 个的、marker 残差中位数超过 2.5 mm 或最大值超过 8 mm 的，都不导出。

`native_nokov_articulation.json` 还要求每指至少三个实测点。它限制各指关节的屈伸、扭转和侧摆，根据每手标定的偏角检查实测 marker 与 SDK 骨链共同支持的转向，并在可靠视角微调轮廓。双手是否同时通过、该视角是否完整，会进一步影响训练标签数量。[逐指拟合和输出说明](../joint_refit/README_zh.md)

### 中断后继续

任何一步失败后，修好原因，用同一个输出目录加 `--resume` 再跑。已经完成的步骤会跳过，中断时做了一半的步骤会删掉重做：

```bash
bash label_export/export.sh \
  --recording /path/to/recording \
  --optimization-config label_export/configs/native_nokov_articulation.json \
  --output /path/to/existing-output --resume
```

如果录制、初始标定或配置和上次不一样，程序会拒绝续跑，这时请换新目录。`--resume` 只对本版本开始的运行有效，更早的输出目录没有完成记录。

## 汇总旧版 joint_refit 输出并训练

在仓库根目录执行，汇总带有检查记录的旧版 joint_refit 导出。若额外指定的旧标签位于其他位置，可加 `--extra /path/to/export/merged`。

```bash
python training/assemble_joint_refit_trainset.py --work-root ../work \
  --output training/datasets/joint_refit_new
```

每段末尾约 10% 时间留给验证。v4 导出包含本段训练和验证清单。用新数据训练时复制 v4 配方，将 `paths.dataset_root` 指向目标数据集并设置独立的输出目录。[训练命令](../../training/README.md)

标签里的 `approved_for_training` 仍然是 `false`。这只是人工确认标记，训练脚本不读它。

## 两设备数据放在不同目录

```bash
bash label_export/export.sh \
  --ego /path/to/ego \
  --nokov /path/to/session/nokov
```

## 原生基线与 joint_refit 的常用选项

在上述命令末尾按需添加：

| 选项 | 用途 |
| --- | --- |
| `--output /path/to/new-output` | 自己指定输出位置 |
| `--observations-only` | 仅完成对齐、逐帧 RGB 对应与多目几何检查，输出观测视频；不拟合 MANO |
| `--dry-run` | 检查输入、查看执行步骤；不训练、不创建输出 |
| `--sample-stride 8` | 每隔 8 帧导出，默认值；通过质量筛选才保留 |
| `--source-fps 30` | 原视频帧率，默认 30；用于设置可视化回放速度 |
| `--device cpu` | 使用 CPU；默认 CUDA |
| `--resume --output 上次的目录` | 中断后继续，跳过已完成的步骤 |
| `--seed-alignment /path/to/alignment.json` | 设备重新安装后指定新的初始安装标定 |
| `--joint --marker-offset-mm 0` | 额外生成实验性四目 MANO 联合结果，零偏移 |
| `--joint --marker-offset-mm 2` | 额外生成实验性四目 MANO 联合结果，2 mm 偏移 |

目前建议先看默认模式。联合模式已改为保留关节约束的受限修正 v2；不合格帧回退到基线，当前数据是否能改善仍以验收结果为准。相关诊断见完整说明。
联合模式同时保留默认结果，联合标签/视频分别在 `joint/export/merged/`、`joint/export/videos/`。

当前入口适用单个 `part0001`；NOKOV 录到单手或双手都可以，会自动识别。输出目录必须是新目录。相机标定读取本次录制；初始安装标定默认沿用已验证的 11 月 9 日标定，设备安装变化后需要更新。

## 单独验收四目观测

```bash
bash label_export/export.sh \
  --recording /path/to/recordings/pair_20261111_192916 \
  --observations-only
```

报告和四路匹配视频位于新输出目录的 `rgb_observations/`。蓝圈是 NOKOV 投影初值，黄点是 RGB 匹配，绿点是至少三目几何一致的观测；绿色不等于已经确认 marker 身份或标签精度。

## 24 点试拟合实验（不替换基线）

仅适用于当前 `pair_20261111_192916`，自动生成新的实验目录：

```bash
bash label_export/pipeline/calibration/marker24_pilot/run.sh
```

[详细说明与当前结果](../pipeline/calibration/marker24_pilot/README.md)。


## 可选：手动调整个人手型与 mesh

```bash
bash label_export/pipeline/calibration/manual_shape_tuner/start.sh
```

打开 http://127.0.0.1:8767/ ，调整后点击“保存全部调整到本机”。本工具目前针对已有 20261111 录制及 PERSONAL-3 产物。

## 显式启用 24 marker＋共享个人手型＋四目轮廓路线

```bash
bash label_export/export.sh \
  --recording /path/to/recordings/pair_20261111_192916 \
  --optimization-config label_export/configs/native_personal_marker24.json
```

完整开关、阶段、输出位置和配置说明见 [优化路线执行命令](../../docs/EGO_NOKOV_PERSONAL_MARKER24_COMMANDS_zh.md)。不传配置或 `enabled: false` 执行基线；优化结果在单独的 `optimized/`。模板的参考帧和留出区间针对上述录制，新录制需更新。

## 加载已导出标签进行交互可视化

```bash
bash scripts/view_wilor_labels.sh --dataset /path/to/output/optimized/export/merged
```

打开 http://127.0.0.1:8770/ ，可切相机／帧、显示左右手 mesh、缩放、播放和全屏。[完整查看器说明](../../docs/WILOR_LABEL_VIEWER_zh.md)。

## 优质关键帧筛选与固定手型标定（当前录制实验）

```bash
bash label_export/pipeline/calibration/keyframe_calibration/run.sh
```

基于 `pair_20261111_192916` 已完成的基线与分割审核，自动选择左右手各 16 个多目关键时刻，标定并固定手型／附着，再生成验证报告和四路对照视频。[结果、适用范围和说明](../pipeline/calibration/keyframe_calibration/README_zh.md)。这是独立实验入口，原始数据导出配置没有自动切换；尚未批准为训练真值。

## 完整轮廓驱动共享手型（独立拟合对照）

```bash
bash label_export/pipeline/calibration/full_silhouette/run.sh
```

使用当前录制已筛选的优质分割，比较“只改共享手型”和“标定帧动作小幅修正”两组，生成独立评分及四路近景视频；没有替换默认标签导出。[结果与说明](../pipeline/calibration/full_silhouette/README_zh.md)。

## 假定 SDK 已配置内部偏移：标签对照

```bash
bash label_export/pipeline/calibration/sdk_skeleton_fit/run.sh \
  --assume-sdk-internal-offsets
```

固定当前个人手型，比较 SDK Hand 根与 Finger0 公共根两种腕根映射，输出实际双手标签与四路视频。仅启用假设，不修改 NOKOV 配置；当前图像贴合整体变差，不替换旧标签。[结果与说明](../pipeline/calibration/sdk_skeleton_fit/README_zh.md)。


## SDK 方向辅助与 Finger0 腕根候选（独立对照）

```bash
bash label_export/pipeline/calibration/sdk_direction_fit/run.sh
```

保留用户选择的 Finger0 公共根参考；固定当前手型、marker 附着和根平移，比较仅 marker 重拟合与新增 SDK 方向辅助，不采用 SDK 关节位置／骨长硬目标。本轮收益有限，不替换默认标签。[结果、范围与查看入口](../pipeline/calibration/sdk_direction_fit/README_zh.md)。
