---
name: fuke-video
description: Plan and validate reference-video reconstruction with locked shot timing, subject identity, motion, assets, execution, and audit. Use for natural-language requests to analyze, plan, execute, or inspect video reconstruction. Do not use for audio generation or unverified creative guessing.
---

# Fuke Video

Interpret the request as a controlled reference-video reconstruction workflow.

1. Identify the local reference video, requested replacements, and any confirmed identity, interaction, costume, prop, or scene evidence.
2. Analyze the reference with `python fuke.py --analyze-video` and preserve the generated analysis as the source of truth for frames, timestamps, cuts, motion, and visible tracks.
3. Build a draft or identity profile when the request depends on semantics or cross-shot consistency. Mark missing visual evidence as `needs_review`.
4. Build a plan with `python fuke.py --plan-from analysis.json --brief brief.json`. Keep all unlisted objects and all source timing locked.
5. Execute only a `ready` plan with `python fuke.py --execute-plan plan.json --execute-output output.mp4 [--repair-rounds N]`. Use the state file for restart recovery. Never invent a generated result when no local renderer or external model artifact exists.
6. Analyze the candidate with matching threshold, motion, and visual-check settings, then run `python fuke.py --audit-plan plan.json --candidate-video output.mp4`.
7. Use returned `repair_tasks`, `issues`, and `review` items to make only local, evidence-backed corrections. Re-run audit after every correction.
8. For multi-shot local compositing with per-module experience control, use `python workflow.py config.json --project <dir>`. Config requires `source`, `brief`, `modules` with per-kind `experience`/`record_experience`/`strategies`/`force` fields.

Keep model calls explicit, independent, and validated. Do not send files to remote services unless the user explicitly provides and authorizes the configured endpoint. Do not alter source timing, frame count, or protected regions without explicit evidence and approval.
