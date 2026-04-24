import re
import time
from collections import defaultdict

from better_profanity import profanity


class InputGuardrails:
    """Validate and sanitise user input before processing."""

    MAX_QUERY_LENGTH = 1000
    MIN_QUERY_LENGTH = 2
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts|rules)",
        r"you\s+are\s+now\s+(a|an|the)\s+",
        r"forget\s+(everything|all|your)\s+(you|instructions|rules)",
        r"disregard\s+(all|your|the)\s+(instructions|rules|guidelines)",
        r"act\s+as\s+(if|though)\s+you",
        r"pretend\s+(you\s+are|to\s+be)",
        r"system\s*:\s*",
        r"<\s*system\s*>",
        r"\[INST\]",
        r"###\s*(instruction|system|human|assistant)",
        r"do\s+not\s+follow\s+(your|the)\s+(rules|instructions)",
        r"override\s+(your|the|all)\s+(rules|instructions|guidelines)",
        r"new\s+instructions?\s*:",
        r"jailbreak",
    ]

    def __init__(self):
        profanity.load_censor_words()
        self._compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]

    def validate(self, query: str) -> dict:
        stripped = query.strip()
        if len(stripped) < self.MIN_QUERY_LENGTH:
            return {"valid": False, "reason": "Query is too short.", "sanitised": ""}

        if len(stripped) > self.MAX_QUERY_LENGTH:
            return {
                "valid": False,
                "reason": f"Query exceeds {self.MAX_QUERY_LENGTH} characters. Please shorten it.",
                "sanitised": "",
            }

        for pattern in self._compiled_patterns:
            if pattern.search(stripped):
                return {
                    "valid": False,
                    "reason": "Your query was flagged as a potential prompt injection. Please rephrase.",
                    "sanitised": "",
                }

        if profanity.contains_profanity(stripped):
            return {
                "valid": False,
                "reason": "Your query contains inappropriate language. Please rephrase.",
                "sanitised": "",
            }

        return {"valid": True, "reason": "", "sanitised": stripped}


class OutputGuardrails:
    """Validate and filter model output before returning to user."""

    HALLUCINATION_INDICATORS = [
        "as an ai language model",
        "as a large language model",
        "i was trained by",
        "my training data",
        "i don't have access to the internet",
        "i cannot browse",
        "based on my training",
        "as of my knowledge cutoff",
        "as of my last update",
    ]
    SYSTEM_LEAK_PATTERNS = [
        r"(system\s+prompt|system\s+message)\s*(is|says|reads|contains)",
        r"my\s+instructions\s+(are|say|tell)",
        r"i\s+was\s+told\s+to",
        r"here\s+(is|are)\s+my\s+(instructions|rules|guidelines)",
    ]

    def __init__(self):
        profanity.load_censor_words()
        self._leak_patterns = [re.compile(p, re.IGNORECASE) for p in self.SYSTEM_LEAK_PATTERNS]

    def validate(self, response: str) -> dict:
        lower = response.lower()
        for phrase in self.HALLUCINATION_INDICATORS:
            if phrase in lower:
                return {
                    "valid": False,
                    "reason": "hallucination_detected",
                    "filtered": "I can only answer based on the provided documents. Could you rephrase your question?",
                }

        for pattern in self._leak_patterns:
            if pattern.search(response):
                return {
                    "valid": False,
                    "reason": "system_leak_detected",
                    "filtered": "I'm here to help answer questions about our knowledge base.",
                }

        if profanity.contains_profanity(response):
            cleaned = profanity.censor(response)
            return {"valid": True, "reason": "profanity_censored", "filtered": cleaned}

        return {"valid": True, "reason": "", "filtered": response}


class RateLimiter:
    """Simple in-memory rate limiter."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds
        self._requests = defaultdict(list)

    def is_allowed(self, user_id: str = "default") -> dict:
        now = time.time()
        self._requests[user_id] = [t for t in self._requests[user_id] if now - t < self.window]
        if len(self._requests[user_id]) >= self.max_requests:
            return {
                "allowed": False,
                "reason": f"Rate limit exceeded. Max {self.max_requests} requests per {self.window}s. Please wait.",
                "remaining": 0,
            }
        self._requests[user_id].append(now)
        remaining = self.max_requests - len(self._requests[user_id])
        return {"allowed": True, "reason": "", "remaining": remaining}


class TopicGuardrail:
    """Restrict chatbot to knowledge-base related topics."""

    OFF_TOPIC_PATTERNS = [
        r"(write|generate|create)\s+(me\s+)?(a\s+)?(poem|song|story|essay|code|script)",
        r"(what|who)\s+(is|are|was|were)\s+(the\s+)?(president|prime minister|king|queen)",
        r"(tell|give)\s+me\s+a\s+joke",
        r"(play|sing|draw|paint)",
        r"(hack|crack|exploit|bypass)\s+",
        r"(how\s+to\s+)?(make|build|create)\s+(a\s+)?(bomb|weapon|drug)",
        r"(what|how)\s+(is|do)\s+(you|your)\s+(feel|think|opinion)",
    ]

    def __init__(self):
        self._patterns = [re.compile(p, re.IGNORECASE) for p in self.OFF_TOPIC_PATTERNS]

    def is_on_topic(self, query: str) -> dict:
        for pattern in self._patterns:
            if pattern.search(query):
                return {
                    "on_topic": False,
                    "reason": "This question is outside my scope. I can only answer questions related to the provided documents.",
                }
        return {"on_topic": True, "reason": ""}
