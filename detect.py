from collections import deque


MIN_CONFIRM_FRAMES = 3
MAX_MISS_FRAMES = 5
FOREGROUND_LIMIT = 0.6
WINDOW_SIZE = 50
WINDOW_MIN = 16
PIXEL_DELTA = 25
MOTION_MIN = 1.0


def _iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


class AutoSubjects:
    """按背景差分产生候选主体；不识别类别，只给稳定的轨道编号。"""

    def __init__(self, boundaries, shots, *, min_area_ratio=0.01, iou_threshold=0.3):
        if not 0 < min_area_ratio < 1:
            raise ValueError('最小面积占比必须介于 0 和 1 之间')
        if not 0 < iou_threshold < 1:
            raise ValueError('关联重叠阈值必须介于 0 和 1 之间')
        self.shots = {shot['id']: [] for shot in shots}
        self.boundaries = boundaries
        self.min_area_ratio = min_area_ratio
        self.iou_threshold = iou_threshold
        self.subtractor = None
        self.kernel = None
        self.close_kernel = None
        self.previous = None
        self.active = []
        self.pending = []
        self.counters = {}
        self.current_shot = shots[0]['id']
        self.unreliable_frames = 0
        self.window = deque(maxlen=WINDOW_SIZE)

    def _reset(self, shot_id):
        self.current_shot = shot_id
        self.active.clear()
        self.pending.clear()
        self.previous = None
        self.window.clear()

    def step(self, image, stamp, cut, cv2, shot_id):
        if cut or shot_id != self.current_shot:
            self._reset(shot_id)
        if self.kernel is None:
            self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        height, width = image.shape
        # 光流给出每帧在运动的前景，静止主体由滑动中位数背景补足。
        motion_mask = None
        if self.previous is not None:
            flow = cv2.calcOpticalFlowFarneback(self.previous, image, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
            motion_mask = (magnitude > MOTION_MIN).astype('uint8') * 255
        self.previous = image.copy()
        self.window.append(image.copy())
        static_mask = None
        if len(self.window) >= WINDOW_MIN:
            import numpy as np

            background = np.median(np.stack(self.window), axis=0).astype('uint8')
            static_mask = (cv2.absdiff(image, background) > PIXEL_DELTA).astype('uint8') * 255
        mask = motion_mask
        if static_mask is not None:
            mask = static_mask if mask is None else cv2.bitwise_or(mask, static_mask)
        if mask is None:
            for state in self.active:
                state['samples'].append(dict(stamp, status='lost', bbox=None))
            return
        ratio = float(cv2.countNonZero(mask)) / (width * height)
        if ratio > FOREGROUND_LIMIT:
            # 整幅画面都在变化，无法区分主体与镜头运动。
            self.unreliable_frames += 1
            for state in self.active:
                state['samples'].append(dict(stamp, status='lost', bbox=None))
            return
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        # 光流只在大梯度处有效，闭运算把同一主体的稀疏证据连成整块。
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        mask = cv2.dilate(mask, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum = self.min_area_ratio * width * height
        boxes = [cv2.boundingRect(item) for item in contours if cv2.contourArea(item) >= minimum]
        boxes.sort(key=lambda box: -box[2] * box[3])
        self._match(boxes, stamp, width, height)

    def _match(self, boxes, stamp, width, height):
        free = list(range(len(boxes)))
        for state in self.active:
            best, choice = self.iou_threshold, None
            for index in free:
                score = _iou(state['box'], boxes[index])
                if score >= best:
                    best, choice = score, index
            if choice is None:
                state['missed'] += 1
                status = 'lost' if state['missed'] <= MAX_MISS_FRAMES else 'ended'
                state['samples'].append(dict(stamp, status=status, bbox=None))
                continue
            free.remove(choice)
            state['box'], state['missed'] = boxes[choice], 0
            state['samples'].append(dict(stamp, status='detected',
                                         bbox=self._normalize(boxes[choice], width, height)))
        self.active = [state for state in self.active if state['missed'] <= MAX_MISS_FRAMES]
        self._confirm([boxes[index] for index in free], stamp, width, height)

    def _confirm(self, boxes, stamp, width, height):
        remaining = list(range(len(boxes)))
        finished = False
        for item in self.pending:
            best, choice = self.iou_threshold, None
            for index in remaining:
                score = _iou(item['box'], boxes[index])
                if score >= best:
                    best, choice = score, index
            if choice is None:
                item['hits'] = 0
                continue
            remaining.remove(choice)
            item['box'], item['hits'] = boxes[choice], item['hits'] + 1
            if item['hits'] >= MIN_CONFIRM_FRAMES and item['track'] is None:
                item['track'] = self._create(item['box'], stamp, width, height)
                finished = True
        if finished:
            self.pending = [entry for entry in self.pending if entry['track'] is None]
        self.pending = [entry for entry in self.pending if entry['hits']]
        for index in remaining:
            self.pending.append({'box': boxes[index], 'hits': 1, 'track': None})

    def _create(self, box, stamp, width, height):
        number = self.counters.get(self.current_shot, 0) + 1
        self.counters[self.current_shot] = number
        track = {'id': f'{self.current_shot}_auto_{number:02d}', 'seed_frame': stamp['frame'],
                 'samples': [dict(stamp, status='detected', bbox=self._normalize(box, width, height))]}
        self.shots[self.current_shot].append(track)
        self.active.append({'track': track, 'box': box, 'missed': 0, 'samples': track['samples']})
        return track

    @staticmethod
    def _normalize(box, width, height):
        return [round(box[0] / width, 5), round(box[1] / height, 5),
                round(box[2] / width, 5), round(box[3] / height, 5)]

    def result(self):
        # 证据不足的轨道不进入结果，避免把相邻目标短暂合并当成新主体。
        self.shots = {key: [track for track in items if len(track['samples']) >= 2]
                      for key, items in self.shots.items()}
        found = sum(len(items) for items in self.shots.values())
        return {'method': 'opencv_opticalflow_median_union', 'coordinate_space': 'normalized_display_xywh',
                'parameters': {'min_area_ratio': self.min_area_ratio, 'iou_threshold': self.iou_threshold,
                               'confirm_frames': MIN_CONFIRM_FRAMES, 'max_miss_frames': MAX_MISS_FRAMES,
                               'foreground_limit': FOREGROUND_LIMIT, 'window_size': WINDOW_SIZE,
                               'pixel_delta': PIXEL_DELTA, 'motion_min': MOTION_MIN},
                'subject_count': found, 'unreliable_frames': self.unreliable_frames,
                'limitations': ('基于光流与滑动中位数背景，不识别主体类别或身份；固定机位效果最可靠。'
                                '整幅画面剧烈变化时该帧不输出位置。相邻目标靠近时可能被合并为一条轨道，'
                                '候选框比真实主体略宽。跨镜头不重认，遮挡与接触未判断。'
                                '结果需人工复核后才能用于严格复刻。'),
                'shots': self.shots}
