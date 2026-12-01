"""Read bounded progress snapshots from a single raw fitting step."""
import json
import os
import re


# Each marker is created when its operation starts or the preceding one finishes.
# The ordinal describes workflow position, not the fraction of running time.
PHASES = {
    1: [('准备四路视频与动捕输入', None)],
    2: [('整理四路视频', None), ('对齐 IMU 与动捕时钟', 'native/processed/ego/normalized_multiview/manifest.json')],
    3: [('初始空间标定', None), ('四相机联合标定', 'native/processed/alignment/dual_alignment.json')],
    4: [('基线拟合', None), ('轮廓与关节重拟合', 'records/legacy_seed/stride4/console.log'),
        ('稠密姿态拟合', 'records/subprocess/runner_dense.log')],
    5: [('时序约束', None), ('导出时序结果', 'records/legacy_solver/motion_export.log'),
        ('处理快速动作片段', 'legacy_stages/joint_motion_20261119/fast_clips.json')],
    6: [('拟合指尖支点', None), ('复核腕部参照', 'review/wrist_targets.json')],
    7: [('复核腕部参照', None), ('拟合腕带', 'records/subprocess/runner_cuff.log'),
        ('拟合手指解剖', 'records/subprocess/runner_anatomy.log')],
    8: [('拟合掌指偏移', None)],
    9: [('整理多视图与手部轨迹', None), ('生成姿态序列', 'geometry_input/{group}/paired_input/summary.json'),
        ('筛查姿态', 'geometry_input/{group}/decisions')],
    10: [('检查曝光可见性', None), ('写入逐曝光标签', 'index.jsonl'), ('校验文件摘要', 'export_sha256.part')],
    11: [('汇总样本与剔除记录', None), ('按时间划分训练与验证', 'rejected.jsonl')],
    12: [('验证几何与训练读取', None), ('复核标签与预览', 'loader_check.json')],
}


def recent(path, started):
    try:
        return path.stat().st_mtime >= started
    except FileNotFoundError:
        return False


def tail_lines(path):
    """Ignore partial lines at either end, including a concurrent writer's last line."""
    try:
        with path.open('rb') as stream:
            offset = max(0, stream.seek(0, os.SEEK_END) - 8192)
            stream.seek(offset)
            if offset:
                stream.readline(8192)
            return stream.read(8192).decode('utf-8', errors='replace').split('\n')[:-1]
    except FileNotFoundError:
        return []


def fraction(label, done, total, unit):
    if total > 0 and 0 <= done <= total:
        percent = 100 if done == total else min(99, round(100 * done / total))
        return f'{label} {done}/{total} {unit}（{percent}%）'


def solver_detail(step, path):
    lines = tail_lines(path)
    for line in reversed(lines):
        if step == 8:
            match = re.fullmatch(r'processed (\d+) / (\d+)', line)
            if match:
                return fraction('约束拟合', *map(int, match.groups()), '姿态')
            if line.startswith('checked ') or ' four_mcp_tip_guard ' in line:
                return '复核指尖与关节约束'
            if "'remaining':" in line:
                return '复核指尖与关节约束'
            if line.startswith('refined '):
                return '开始约束拟合'
            if ' mild root displacement ' in line or ' mcp_outward_mild ' in line:
                return '拟合掌指偏移'
        elif step == 7:
            match = re.fullmatch(r'(left|right|hard|soft)( locked)? (\d+) / (\d+)', line)
            if match:
                hand = {'left': '左手', 'right': '右手', 'hard': '硬约束', 'soft': '软约束'}[match[1]]
                return fraction(hand + ('锁定' if match[2] else '拟合'), int(match[3]), int(match[4]), '姿态')
            if line.strip() and not line.startswith((' ', '/')):
                return None
        elif step == 4:
            match = re.fullmatch(r'keyframe selection (\d+) / (\d+)', line)
            if match:
                return fraction('选帧', *map(int, match.groups()), '条轮廓')
            match = re.match(r'(left|right) A \{"step": (\d+),', line)
            if match:
                return f'轮廓优化第 {int(match[2]) + 1} 次迭代'
            if line.startswith(('left ', 'right ')):
                return None


def step_detail(root, step, started, log):
    phases = PHASES[step]
    for index in reversed(range(len(phases))):
        name, marker = phases[index]
        if marker is None or recent(root / marker.format(group=root.name), started):
            break
    label = f'环节 {index + 1}/{len(phases)} {name}' if len(phases) > 1 else name
    detail = None
    if step == 1:
        for ego in (root / 'converted').glob('EGO*'):
            if ego.is_symlink():
                return '核对原生 MP4 与动捕输入'
            part = ego / 'part0001'
            # The converter removes its MKV only after validating the MP4 and PTS.
            complete = sum(1 for pts in part.glob('*_part0001_pts.csv')
                           if recent(pts, started) and not pts.with_name(
                               pts.name.removesuffix('_pts.csv') + '.mkv').exists())
            return f'解包并校验视频 · 已校验 {complete}/4 台相机'
    elif step == 3:
        path = root / 'records/step03/calibration_progress.json'
        if recent(path, started):
            try:
                row = json.loads(path.read_text())
                if row['phase'] == index:
                    detail = fraction(row['operation'], row['done'], row['total'], '帧')
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                pass
    elif log and (step, log.name) in {
        (4, 'fit.log'), (4, 'select.log'), (7, 'runner_cuff.log'), (8, 'runner_mcp.log')
    }:
        detail = solver_detail(step, root / log)
        if step == 8 and detail:
            return detail
    elif step == 10 and index == 1:
        for line in reversed(tail_lines(root / 'index.jsonl')):
            try:
                return f'{label} · 已写 {int(json.loads(line)["index"]) + 1} 份'
            except (ValueError, KeyError, TypeError):
                continue
    return f'{detail} · {label}' if detail else label
