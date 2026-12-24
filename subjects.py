import math


class SubjectTracks:
    def __init__(self, seeds, boundaries, shots):
        if not isinstance(seeds, list):
            raise ValueError('主体标注必须是 JSON 数组')
        ranges = {shot['id']: (start, end) for shot, start, end in zip(shots, boundaries, boundaries[1:])}
        self.shots = {key: [] for key in ranges}
        self.starts = {}
        self.active = []
        used = set()
        for seed in seeds:
            if not isinstance(seed, dict):
                raise ValueError('主体标注必须是对象')
            shot_id, ident, frame, box = (seed.get(k) for k in ('shot_id', 'id', 'frame', 'bbox'))
            if not isinstance(shot_id, str) or shot_id not in ranges or not isinstance(ident, str) or not ident.strip():
                raise ValueError('主体标注需要有效的镜头编号和主体编号')
            start, end = ranges[shot_id]
            if (shot_id, ident) in used or type(frame) is not int or not start <= frame < end:
                raise ValueError(f'{shot_id}/{ident} 编号重复或标注帧不在镜头内')
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in box)
                    or box[2] <= 0 or box[3] <= 0 or box[0] + box[2] > 1 or box[1] + box[3] > 1):
                raise ValueError(f'{shot_id}/{ident} 的 bbox 必须是画面内的归一化 [x,y,w,h]')
            used.add((shot_id, ident))
            track = {'id': ident, 'seed_frame': frame, 'samples': []}
            self.shots[shot_id].append(track)
            self.starts.setdefault(frame, []).append((track, box))

    def step(self, image, stamp, cut, cv2):
        if cut:
            self.active.clear()
        height, width = image.shape
        for state in self.active:
            track, template, x, y = state
            sample = dict(stamp, status='lost', bbox=None)
            if template is not None:
                h, w = template.shape
                radius = max(12, min(48, max(h, w)))
                left, top = max(0, x - radius), max(0, y - radius)
                area = image[top:min(height, y + h + radius), left:min(width, x + w + radius)]
                scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
                # 排除同一峰附近的位置，再比较是否有另一个同样可信的候选。
                scores[max(0, dy-max(2,h//3)):dy+max(2,h//3)+1,
                       max(0, dx-max(2,w//3)):dx+max(2,w//3)+1] = -1
                if score >= 0.75 and score - float(scores.max()) >= 0.08:
                    state[2:] = [left + dx, top + dy]
                    sample.update(status='tracked', bbox=[state[2]/width, state[3]/height, w/width, h/height],
                                  score=round(score, 4))
                else:
                    state[1] = None
            track['samples'].append(sample)
        for track, box in self.starts.get(stamp['frame'], []):
            # 消除归一化坐标换算在整数边界处的浮点尾差，避免静止框被多取一列或一行。
            x, y = math.floor(round(box[0] * width, 10)), math.floor(round(box[1] * height, 10))
            right = math.ceil(round((box[0] + box[2]) * width, 10))
            bottom = math.ceil(round((box[1] + box[3]) * height, 10))
            template = image[y:bottom, x:right].copy()
            if min(template.shape) < 6 or template.std() < 5:
                template = None
            self.active.append([track, template, x, y])
            track['samples'].append(dict(stamp, status='seed', bbox=box))

    def result(self):
        return {'method': 'seeded_template_match', 'coordinate_space': 'normalized_display_xywh',
                'limitations': '镜头内从标注帧向后跟踪；固定模板不估计大小变化。丢失后不自动重认，不判断真实遮挡、接触或动作。',
                'shots': self.shots}
