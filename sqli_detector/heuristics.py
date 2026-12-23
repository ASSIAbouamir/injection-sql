"""Rule-based fallback used by the demo when no trained model is available."""

import re

# Pattern -> weight. Plain SQL statements (SELECT, INSERT...) have low weights because
# they are normal on their own.
RULES = [
    (r"union\s+select", 0.95),
    (r"union\s+all\s+select", 0.98),
    (r"or\s+\d+\s*=\s*\d+", 0.90),
    (r"or\s+'[^']+'\s*=\s*'[^']+'", 0.90),
    (r"or\s+\"[^\"]+\"\s*=\s*\"[^\"]+\"", 0.90),
    (r"--\s*$", 0.85),
    (r"/\*.*?\*/", 0.80),
    (r"xp_cmdshell", 0.99),
    (r"waitfor\s+delay", 0.99),
    (r"pg_sleep\s*\(", 0.99),
    (r"dbms_pipe\.receive_message", 0.99),
    (r"select\s+.*?\s+from", 0.60),
    (r"drop\s+table", 0.85),
    (r"insert\s+into", 0.70),
    (r"update\s+.*?\s+set", 0.70),
    (r"delete\s+from", 0.75),
    (r"char\s*\(", 0.80),
    (r"ascii\s*\(", 0.70),
    (r"@@version", 0.95),
    (r"version\s*\(", 0.80),
    (r"information_schema", 0.95),
]

ATTACK_THRESHOLD = 0.75


def heuristic_predict(text: str) -> tuple[int, float]:
    """Return (label, score) from the strongest matching rule."""
    lowered = text.lower().strip()
    score = max((weight for pattern, weight in RULES if re.search(pattern, lowered)), default=0.02)
    return int(lowered != "" and score >= ATTACK_THRESHOLD), score if lowered else 0.0
