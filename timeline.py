from dataclasses import dataclass


@dataclass(frozen=True)
class Shot:
    id: str
    start_ms: int
    end_ms: int
    speakers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Phrase:
    text: str
    duration_ms: int


def plan_dialogue(
    shots: list[Shot],
    start_shot: str,
    speaker: str,
    phrases: list[Phrase],
    *,
    spill_shots: tuple[str, ...] = (),
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> dict:
    """用已测量的语音短句时长排程，不改切点，不推测字数对应的时长。"""
    by_id = {shot.id: index for index, shot in enumerate(shots)}
    if len(by_id) != len(shots) or start_shot not in by_id:
        raise ValueError('镜头编号必须唯一，且必须指定有效的起始镜头')
    if not speaker or not phrases:
        raise ValueError('必须提供说话人和至少一个台词片段')
    for index, shot in enumerate(shots):
        if not shot.id or type(shot.start_ms) is not int or type(shot.end_ms) is not int:
            raise ValueError('镜头须有编号，时间须为整数毫秒')
        if shot.start_ms < 0 or shot.start_ms >= shot.end_ms:
            raise ValueError('镜头起止时间无效')
        if index and shot.start_ms < shots[index - 1].end_ms:
            raise ValueError('镜头必须按时间顺序排列且不能重叠')
    if any(not phrase.text.strip() or type(phrase.duration_ms) is not int
           or phrase.duration_ms <= 0 for phrase in phrases):
        raise ValueError('台词不能为空，实测时长须为正整数毫秒')

    base_index = by_id[start_shot]
    base = shots[base_index]
    begin = base.start_ms if start_ms is None else start_ms
    end = base.end_ms if end_ms is None else end_ms
    if (type(begin) is not int or type(end) is not int
            or not base.start_ms <= begin < end <= base.end_ms):
        raise ValueError('原镜头对白窗口必须位于镜头范围内，且使用整数毫秒')
    if speaker not in base.speakers:
        raise ValueError('说话人不在起始镜头中')

    slots = [(base, begin, end)]
    for offset, shot_id in enumerate(spill_shots, start=1):
        index = base_index + offset
        if index >= len(shots) or shots[index].id != shot_id:
            raise ValueError('补读镜头必须从下一镜开始，按原片顺序连续指定')
        shot = shots[index]
        if speaker not in shot.speakers:
            raise ValueError(f'补读镜头 {shot.id} 中没有该说话人')
        slots.append((shot, shot.start_ms, shot.end_ms))

    placements = []
    slot_index = 0
    cursor = begin
    for index, phrase in enumerate(phrases):
        while cursor + phrase.duration_ms > slots[slot_index][2]:
            slot_index += 1
            if slot_index == len(slots):
                return {
                    'status': 'needs_review',
                    'speaker': speaker,
                    'blocked_phrase_index': index,
                    'reason': '锁定时间内无法完整排入台词；请调整配音、拆句或显式开放补读镜头',
                    'placements': [],
                }
            cursor = slots[slot_index][1]
        stop = cursor + phrase.duration_ms
        placements.append({
            'shot_id': slots[slot_index][0].id,
            'text': phrase.text,
            'start_ms': cursor,
            'end_ms': stop,
            'spill': slot_index != 0,
        })
        cursor = stop
    return {'status': 'ready', 'speaker': speaker, 'placements': placements}
