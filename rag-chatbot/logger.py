import json
import os
from datetime import datetime

LOG_FILE = "chatbot_logs.jsonl"


def log_interaction(
    user_id: str,
    question: str,
    answer: str,
    sources: list,
    blocked: bool,
    block_reason: str = "",
) -> None:
    """Append one interaction to a JSONL log file."""
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "user_id": user_id,
        "question": question,
        "answer": answer[:500],
        "sources": sources,
        "blocked": blocked,
        "block_reason": block_reason,
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def get_stats() -> dict:
    """Get basic usage stats from the log file."""
    if not os.path.exists(LOG_FILE):
        return {"total": 0, "blocked": 0, "block_rate": 0}

    total = 0
    blocked = 0
    with open(LOG_FILE, encoding="utf-8") as f:
        for line in f:
            total += 1
            entry = json.loads(line)
            if entry.get("blocked"):
                blocked += 1

    return {
        "total": total,
        "blocked": blocked,
        "block_rate": round((blocked / max(total, 1)) * 100, 1),
    }
