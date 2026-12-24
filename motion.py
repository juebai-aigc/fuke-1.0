import math
import subprocess
from tempfile import TemporaryFile

from identity import index_tracks, visible_samples


def analyze_motion(path, ticks, time_base, boundaries, shots, *, motion=True, tracks=None, detector=None):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ValueError('动态分析需要安装 opencv-python-headless') from exc

    width, height = 320, 180
    frame_size = width * height
    command = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
        '-protocol_whitelist', 'file', '-i', str(path), '-map', '0:V:0',
        '-an', '-sn', '-dn', '-vf', f'scale={width}:{height},format=gray',
        '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', '-',
    ]
    records = {shot['id']: [] for shot in shots}
    shot_index = 0
    previous = None
    with TemporaryFile() as errors, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as decoder:
        try:
            for index, tick in enumerate(ticks):
                raw = decoder.stdout.read(frame_size)
                if len(raw) != frame_size:
                    raise ValueError('实际解码帧数少于视频时间轴')
                current = np.frombuffer(raw, dtype=np.uint8).reshape(height, width)
                if index == boundaries[shot_index + 1]:
                    shot_index += 1
                    previous = None
                entry = {'frame': index, 'pts': tick,
                         'time_ms': round((tick - ticks[0]) * time_base * 1000)}
                if detector is not None:
                    detector.step(current, entry, previous is None, cv2, shots[shot_index]['id'])
                if tracks is not None:
                    tracks.step(current, entry, previous is None, cv2)
                if motion:
                    if previous is None:
                        entry['status'] = 'shot_start'
                    else:
                        entry.update(_estimate(previous, current, cv2, np))
                    records[shots[shot_index]['id']].append(entry)
                previous = current
            if decoder.stdout.read(1):
                raise ValueError('实际解码帧数多于视频时间轴')
            if decoder.wait():
                raise ValueError('FFmpeg 动态分析解码失败')
        finally:
            if decoder.poll() is None:
                decoder.kill()
    return {
        'method': 'opencv_lk_ransac', 'analysis_size': [width, height],
        'limitations': '画面缩放为固定尺寸，位移使用分析画布像素。整体画面运动不等于真实运镜；未识别人物动作或对象身份。',
        'shots': records,
    }


def _estimate(previous, current, cv2, np):
    result = {'status': 'unreliable', 'mean_luma_change': round(float(cv2.mean(cv2.absdiff(previous, current))[0]), 3)}
    points = cv2.goodFeaturesToTrack(previous, 250, 0.01, 7)
    if points is None or len(points) < 8:
        return result
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None or valid is None:
        return result
    mask = valid.ravel().astype(bool)
    source, target = points[mask].reshape(-1, 2), moved[mask].reshape(-1, 2)
    if len(source) < 8:
        return result
    transform, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=2)
    if transform is None or inliers is None:
        return result
    count = int(inliers.sum())
    ratio = count / len(source)
    if count < 8 or ratio < 0.5:
        return result
    height, width = current.shape
    center = np.array([width / 2, height / 2])
    displacement = transform[:, :2] @ center + transform[:, 2] - center
    residuals = np.linalg.norm(source @ transform[:, :2].T + transform[:, 2] - target, axis=1)
    return result | {
        'status': 'estimated', 'center_dx': round(float(displacement[0]), 3),
        'center_dy': round(float(displacement[1]), 3),
        'scale': round(float(np.hypot(transform[0, 0], transform[1, 0])), 5),
        'rotation_deg': round(float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))), 3),
        'track_count': len(source), 'inlier_ratio': round(ratio, 3),
        'median_residual_px': round(float(np.median(residuals)), 3),
    }


def motion_index(entries, bounds):
    records = {}
    for entry in entries:
        frame = entry['frame']
        if type(frame) is not int or not bounds[0] <= frame < bounds[1] or frame in records:
            raise ValueError('画面运动记录的帧编号重复或越界')
        if entry['status'] == 'estimated':
            values = [entry[k] for k in ('center_dx', 'center_dy', 'rotation_deg', 'scale')]
            if any(type(v) not in (float, int) or not math.isfinite(v) for v in values) or entry['scale'] <= 0:
                raise ValueError('画面运动参数无效')
        records[frame] = entry
    return records


def build_subject_motion(analysis):
    ranges, tracks = index_tracks(analysis)
    motion = analysis['motion']
    width, height = motion['analysis_size']
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError('运动分析画布尺寸无效')
    records = {sid: motion_index(motion['shots'][sid], bounds) for sid, bounds in ranges.items()}
    shots = {sid: [] for sid in ranges}
    for (sid, tid), track in tracks.items():
        samples = []
        previous = None
        for sample in visible_samples(track['samples'], *ranges[sid]):
            frame = sample['frame']
            if previous is not None and frame <= previous:
                raise ValueError('主体运动轨道帧重复或乱序')
            x, y, w, h = sample['bbox']
            # 画面位移相对于画布中心，旋转和缩放也必须在相同坐标系中计算。
            cx, cy = (x + w / 2 - 0.5) * width, (y + h / 2 - 0.5) * height
            transform = records[sid].get(frame, {})
            if previous is None or previous + 1 != frame:
                item = {'status': 'needs_review', 'reason': '轨道起点或缺少连续可见帧'}
            elif transform.get('status') != 'estimated':
                item = {'status': 'needs_review', 'reason': '整体画面运动不可靠'}
            else:
                angle = math.radians(transform['rotation_deg'])
                a, b = transform['scale'] * math.cos(angle), transform['scale'] * math.sin(angle)
                dx = cx - (a * px - b * py + transform['center_dx'])
                dy = cy - (b * px + a * py + transform['center_dy'])
                item = {'status': 'estimated', 'residual_dx': round(dx, 4), 'residual_dy': round(dy, 4)}
            samples.append(dict(item, frame=frame))
            previous, px, py = frame, cx, cy
        shots[sid].append({'track_id': tid, 'samples': samples})
    return {'method': 'center_similarity_residual', 'analysis_size': [width, height],
            'limitations': '仅计算连续可见帧上主体中心相对整体画面的残余位移（画布像素），不代表真实相机轨迹或骨骼动作。',
            'shots': shots}
