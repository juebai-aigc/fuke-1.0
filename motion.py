import subprocess
from tempfile import TemporaryFile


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
