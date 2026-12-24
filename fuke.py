import argparse
import json
from pathlib import Path

from timeline import Phrase, Shot, plan_dialogue


def main() -> int:
    parser = argparse.ArgumentParser(description='在锁定的镜头时间轴内规划对白')
    parser.add_argument('input', type=Path, help='UTF-8 JSON，含 shots、start_shot、speaker、phrases；可选 spill_shots、start_ms、end_ms')
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding='utf-8-sig'))
        result = plan_dialogue(
            [Shot(**shot) for shot in data['shots']],
            data['start_shot'],
            data['speaker'],
            [Phrase(**phrase) for phrase in data['phrases']],
            spill_shots=tuple(data.get('spill_shots', [])),
            start_ms=data.get('start_ms'),
            end_ms=data.get('end_ms'),
        )
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        parser.exit(2, f'输入无效：{exc}\n')
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result['status'] == 'ready' else 1


if __name__ == '__main__':
    raise SystemExit(main())
