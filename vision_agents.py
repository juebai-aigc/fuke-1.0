from concurrent.futures import ThreadPoolExecutor


def _observe_agent(setting, references, observe, validate, dimension_names):
    agent = {
        'model': setting[1],
        'status': 'failed',
        'observations': {name: [] for name in dimension_names},
        'error': None,
    }
    try:
        raw = observe(setting, references)
    except (OSError, ValueError):
        agent['error'] = '视觉观察失败。'
        return agent

    try:
        validated = validate(raw, references)
        observations = {}
        for name in dimension_names:
            facts = dict.fromkeys(
                (' '.join(entry['description'].split()), tuple(sorted(set(entry['frames']))))
                for entry in validated[name]
            )
            observations[name] = [
                {'description': description, 'frames': list(frames)}
                for description, frames in facts
            ]
    except ValueError:
        agent['error'] = '视觉观察结果校验失败。'
        return agent

    agent.update(status='ok', observations=observations)
    return agent


def review_shot(settings, references, observe, validate, dimensions) -> dict:
    """并行收集各模型证据，按描述与证据帧集合逐条复核。"""
    if not 2 <= len(settings) <= 4:
        raise ValueError('视觉复核需要配置 2 至 4 个模型。')

    dimension_names = tuple(dimensions)
    with ThreadPoolExecutor(max_workers=len(settings)) as executor:
        futures = [
            executor.submit(_observe_agent, setting, dict(references), observe, validate, dimension_names)
            for setting in settings
        ]
        agents = [future.result() for future in futures]

    observations = {name: [] for name in dimension_names}
    pending_dimensions = []
    review_reasons = {}
    has_failure = any(agent['status'] != 'ok' for agent in agents)
    for name in dimension_names:
        reasons = []
        if has_failure:
            reasons.append('至少一个模型观察失败，无法形成共识。')
        else:
            first = agents[0]['observations'][name]
            fact_sets = [
                {(item['description'], tuple(item['frames'])) for item in agent['observations'][name]}
                for agent in agents
            ]
            shared = fact_sets[0].intersection(*fact_sets[1:])
            observations[name] = [
                {'description': item['description'], 'frames': list(item['frames'])}
                for item in first
                if (item['description'], tuple(item['frames'])) in shared
            ]
            if any(not facts for facts in fact_sets):
                reasons.append('至少一个模型在该维度未提供事实。')
            if any(facts != fact_sets[0] for facts in fact_sets[1:]):
                reasons.append('模型在该维度的描述或证据帧存在分歧。')
        if reasons:
            pending_dimensions.append(name)
            review_reasons[name] = reasons

    return {
        'observations': observations,
        'pending_dimensions': pending_dimensions,
        'agents': agents,
        'review_reasons': review_reasons,
    }
