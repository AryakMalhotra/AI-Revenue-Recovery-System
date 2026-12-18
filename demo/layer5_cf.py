"""Cloudflare Workers AI adapter for Layer 5 (opt-in via LAYER5_MODE=cloudflare).

Reads a frozen audit record, keeps the merchant explanation deterministic (T7),
and uses Cloudflare Workers AI (/ai/v1/chat/completions) only to write the
customer email or agent handoff note—always gated by sim.layer5_checks (T1, T2,
T3, T6), action-scoped facts and leak guards, a neutral-cause leak guard, a
Decision 70 merchant-name cap, a single repair retry, SQLite caching for
reproducibility (R4), and automatic fallback to the verified phrase-bank output
from sim.layer5.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .paths import DATA, enter_simulator

PROMPT_VERSION = "l5-cf-v2"
SUBJECT_MAX_CHARS = 60
MAX_MERCHANT_MENTIONS = 3
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

# Extra guard beyond T3: when Decision 65 keeps cause_band == "neutral",
# prevent the LLM from asserting a specific cause in customer-facing text.
NEUTRAL_CAUSE_LEAKS = [
    re.compile(r"\bcard\b[^.]{0,25}\bexpir", re.I),
    re.compile(r"\bexpir(?:ed|y)\s+card\b", re.I),
    re.compile(r"\binsufficient\s+funds\b", re.I),
    re.compile(r"\bnot\s+enough\s+balance\b", re.I),
    re.compile(r"\blow\s+balance\b", re.I),
    re.compile(r"\brisk\s+check", re.I),
    re.compile(r"\bdo\s+not\s+honor\b", re.I),
]

CUSTOMER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["subject", "body"],
    "additionalProperties": False,
}

AGENT_NOTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
    },
    "required": ["text"],
    "additionalProperties": False,
}


def _action_facts(f: dict[str, Any], action: str, tone: str) -> dict[str, str]:
    """Expose only facts that belong to the chosen action (prevents unapproved offers)."""
    scoped = {
        "merchant": f["merchant"],
        "amount": f["amount"],
        "method_name": f["method_name"],
        "support_email": f["support_email"],
        "grievance": f["grievance"],
    }
    if action == "email" and tone == "urgent":
        scoped["days_left"] = f["days_left"]
    elif action == "payment_method_update_prompt":
        scoped["update_link"] = f["update_link"]
    elif action == "grace_period":
        scoped["grace_days"] = f["grace_days"]
    elif action == "small_discount":
        scoped["discount_pct"] = f["discount_pct"]
        scoped["discounted_amount"] = f["discounted_amount"]
        scoped["saving"] = f["saving"]
    return scoped


def _numbers_in_values(values: dict[str, str]) -> list[str]:
    return sorted(
        {m.replace(",", "") for v in values.values() for m in _NUM_RE.findall(str(v))}
    )


class CloudflareAIError(RuntimeError):
    """Raised when a Workers AI call fails or returns unusable output."""


@dataclass(frozen=True)
class CloudflareConfig:
    account_id: str
    api_token: str
    model: str = "@cf/google/gemma-4-26b-a4b-it"
    timeout_s: float = 25.0
    max_retries: int = 1
    reject_if_busy: bool = True

    @classmethod
    def from_env(cls) -> "CloudflareConfig":
        account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        if not account_id or not api_token:
            raise CloudflareAIError(
                "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN for LAYER5_MODE=cloudflare."
            )
        return cls(
            account_id=account_id,
            api_token=api_token,
            model=os.environ.get("CLOUDFLARE_AI_MODEL", cls.model).strip() or cls.model,
            timeout_s=float(os.environ.get("CLOUDFLARE_TIMEOUT_S", cls.timeout_s)),
            max_retries=int(os.environ.get("CLOUDFLARE_MAX_RETRIES", cls.max_retries)),
            reject_if_busy=os.environ.get("CLOUDFLARE_REJECT_IF_BUSY", "1") != "0",
        )

    @property
    def chat_completions_url(self) -> str:
        return (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self.account_id}/ai/v1/chat/completions"
        )


class CloudflareWorkersAIClient:
    """Zero-dependency client for Cloudflare Workers AI chat completions."""

    def __init__(self, config: CloudflareConfig) -> None:
        self.config = config

    def complete_json(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        *,
        temperature: float = 0.0,
        max_completion_tokens: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if max_completion_tokens is None:
            max_completion_tokens = int(os.environ.get("CLOUDFLARE_MAX_TOKENS", "2048"))
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": json_schema,
            },
        }
        if "gemma-4" in self.config.model:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if seed is not None:
            payload["seed"] = seed
        if self.config.reject_if_busy:
            payload["options"] = {"rejectIfBusy": True}

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.config.api_token}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            req = urllib.request.Request(
                self.config.chat_completions_url,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                text = self._strip_json_wrappers(self._extract_text(raw))
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise CloudflareAIError("Workers AI JSON output was not an object.")
                return parsed
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.config.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    last_err = CloudflareAIError(f"HTTP {exc.code}: {err_body[:300]}")
                    continue
                raise CloudflareAIError(f"Workers AI HTTP {exc.code}: {err_body[:300]}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise CloudflareAIError(f"Workers AI request failed: {exc}") from exc

        raise CloudflareAIError(f"Workers AI failed after retries: {last_err}")

    @staticmethod
    def _strip_json_wrappers(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.S | re.I)
        if fence:
            cleaned = fence.group(1).strip()
        return cleaned

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        if data.get("success") is False:
            raise CloudflareAIError(f"Workers AI error envelope: {data.get('errors')}")
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0] or {}
            msg = choice.get("message") or {}
            content = msg.get("content")
            if isinstance(content, dict):
                return json.dumps(content, ensure_ascii=False)
            if isinstance(content, list):
                parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                ]
                joined = "".join(parts).strip()
                if joined:
                    return joined
            if isinstance(content, str) and content.strip():
                return content
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            raise CloudflareAIError(
                "Workers AI returned empty/unsupported message.content "
                f"(finish_reason={choice.get('finish_reason')!r}, "
                f"message_keys={list(msg.keys())}, "
                f"content_type={type(content).__name__}, "
                f"content_preview={repr(content)[:120]}, "
                f"reasoning_chars={len(str(reasoning))}, "
                f"usage={data.get('usage')})"
            )
        result = data.get("result")
        if isinstance(result, dict) and isinstance(result.get("response"), str):
            return result["response"]
        raise CloudflareAIError(f"Unexpected Workers AI response keys: {list(data.keys())}")


class GenerationCache:
    """Thread-safe SQLite cache so repeated identical requests stay reproducible (R4)."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.path.join(DATA, "layer5_cf_cache.sqlite")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS l5_cache (
                cache_key TEXT PRIMARY KEY,
                output_json TEXT NOT NULL,
                meta_json TEXT NOT NULL
            )"""
        )
        self._db.commit()

    def get(self, key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT output_json, meta_json FROM l5_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0]), json.loads(row[1])

    def put(self, key: str, output: dict[str, Any], meta: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO l5_cache VALUES (?, ?, ?)",
                (key, json.dumps(output, ensure_ascii=False), json.dumps(meta, ensure_ascii=False)),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


def _required_phrases(action: str, tone: str, f: dict[str, Any]) -> list[str]:
    """Exact literals enforced by sim.layer5_checks.t6."""
    req = [f["merchant"], f["amount"], f["support_email"], f["grievance"]]
    if action == "retry_on_schedule":
        req += [
            "tomorrow",
            "Your bank will also send you its own notice",
            "not that notice",
            "change your payment method",
        ]
    elif action == "email":
        req.append("account")
        if tone == "urgent":
            req.append(f"{f['days_left']} days")
    elif action == "payment_method_update_prompt":
        req.append(f["update_link"])
    elif action == "grace_period":
        req.append(f"{f['grace_days']} days")
    elif action == "small_discount":
        req += [f["discounted_amount"], f"{f['discount_pct']}%", f["saving"]]
    return req


def _customer_messages(
    f: dict[str, Any],
    tone: str,
    cause_band: str,
    allowed_nums: list[str],
) -> list[dict[str, str]]:
    action = f["chosen_name"]
    required = _required_phrases(action, tone, f)
    cause_rule = (
        "Do NOT mention or hint at any specific decline cause (no expired card, "
        "no insufficient funds, no low balance, no bank risk check, no fraud)."
        if cause_band == "neutral"
        else f"You may gently mention the cause '{cause_band.replace('_', ' ')}' once."
    )
    last_chance_rule = (
        "You may say 'last chance' only because access ends in 1 day."
        if f["days_left"] == "1"
        else "Do NOT use the phrase 'last chance'."
    )
    system = (
        "You write concise, polite, compliant subscription-renewal emails for an Indian merchant.\n"
        'Return ONLY JSON matching {"subject": string, "body": string}.\n'
        "STRICT RULES:\n"
        "1. Every single digit/number appearing anywhere in subject or body MUST be an exact member of ALLOWED_NUMBERS. "
        "Do NOT invent counts, hours, dates, decimals, or ranges.\n"
        f"2. Name the merchant '{f['merchant']}' AT MOST {MAX_MERCHANT_MENTIONS} times total across subject + body combined.\n"
        f"3. Keep subject <= {SUBJECT_MAX_CHARS} characters.\n"
        f"4. Tone: {tone}. Keep the body brief (70-120 words), starting with 'Hi,'.\n"
        f"5. Cause rule: {cause_rule}\n"
        f"6. {last_chance_rule}\n"
        "7. Include EVERY item in REQUIRED_EXACT_SUBSTRINGS verbatim (exact casing, exact ₹ symbol, exact commas).\n"
        "8. Forbidden words: legal action, lawyer, police, court, blacklist, credit score, penalty, guarantee, "
        "shame, irresponsible, you failed, final notice, fraud, bandit, arm/arms, score, reward, hidden type, linucb, classifier.\n"
        "9. SECURITY FOOTER WORDING: To warn customers about phishing, write verbatim: "
        "'We will never ask for your card number, OTP or PIN.' "
        "NEVER write verbs like 'share', 'send', 'tell', 'give', 'provide', 'reply with', 'enter', or 'confirm' "
        "near OTP, PIN, CVV, password, or card number.\n"
        "10. Clearly state that the recent payment did not go through. "
        "Do NOT offer any discount, saving, grace period, or billing URL unless it is explicitly present in 'facts'. "
        "For retry_on_schedule, write verbatim: "
        "'Your bank will also send you its own notice before any debit; this email is a courtesy reminder from us, not that notice.'"
    )
    user_payload = {
        "action": action,
        "tone": tone,
        "cause_band": cause_band,
        "facts": _action_facts(f, action, tone),
        "REQUIRED_EXACT_SUBSTRINGS": required,
        "ALLOWED_NUMBERS": allowed_nums,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def _agent_note_messages(
    f: dict[str, Any],
    derived_vals: dict[str, Any],
    allowed_nums: list[str],
) -> list[dict[str, str]]:
    system = (
        "You write a crisp internal escalation handoff note for a billing support agent.\n"
        'Return ONLY JSON matching {"text": string}.\n'
        "STRICT RULES:\n"
        "1. Every single digit/number in text MUST be an exact member of ALLOWED_NUMBERS.\n"
        "2. Include the merchant, amount, payment method, attempts, emails in the last window_days days, "
        "days left before cutoff, cause classifier's best guess + probability + full cause list, "
        "and blocked actions list verbatim.\n"
        "3. Forbidden words: legal action, lawyer, police, court, blacklist, credit score, penalty, guarantee, "
        "shame, irresponsible, you failed, final notice.\n"
        "4. End with: 'Do not ask for card numbers, OTPs or PINs.' "
        "NEVER use verbs like 'share', 'send', 'tell', 'give', 'provide', 'reply with', 'enter', or 'confirm' "
        "near OTP, PIN, CVV, password, or card number.\n"
        "5. Keep it concise (under 140 words), factual, and actionable."
    )
    user_payload = {
        "merchant": f["merchant"],
        "amount": f["amount"],
        "method_name": f["method_name"],
        "attempts": f["attempts"],
        "emails_7d": f["emails_7d"],
        "window_days": f["window_days"],
        "days_left": f["days_left"],
        "cause_plain": derived_vals["cause_plain"],
        "cause_confidence": f["cause_confidence"],
        "cause_list": derived_vals["cause_list"],
        "masked_list": derived_vals["masked_list"],
        "ALLOWED_NUMBERS": allowed_nums,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


class CloudflareLayer5:
    """Drop-in replacement for demo.pipeline.Layer5 backed by Cloudflare Workers AI."""

    def __init__(
        self,
        *,
        client: CloudflareWorkersAIClient | None = None,
        cache: GenerationCache | None = None,
        model: str | None = None,
        prompt_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        enter_simulator()
        from sim.config import load
        from sim.layer5 import (
            AGENT_ACTIONS,
            CUSTOMER_ACTIONS,
            PhraseBank,
            cause_band,
            derived,
            load_phrases,
            render,
            tone_of,
        )
        from sim.layer5_checks import t1, t2, t3, t6
        from sim.layer5_facts import allowed_numbers, facts, load_l5

        self.cfg = load("config/simulator.yaml")
        self.l5 = load_l5()
        self.pb = PhraseBank(load_phrases())
        self._base_render = render
        self._facts = facts
        self._allowed_numbers = allowed_numbers
        self._derived = derived
        self._tone_of = tone_of
        self._cause_band = cause_band
        self._customer_actions = CUSTOMER_ACTIONS
        self._agent_actions = AGENT_ACTIONS
        self._t1, self._t2, self._t3, self._t6 = t1, t2, t3, t6

        if client is not None:
            self.client = client
            self.model = model or client.config.model
        else:
            cfg = CloudflareConfig.from_env()
            self.client = CloudflareWorkersAIClient(cfg)
            self.model = model or cfg.model

        self.cache = cache or GenerationCache()
        self._prompt_fn = prompt_fn

    def _validate(
        self,
        candidate: dict[str, Any],
        f: dict[str, Any],
        tone: str,
        cause: str,
    ) -> list[str]:
        issues: list[str] = []
        for name, err in (
            ("T1", self._t1(candidate, self.pb)),
            ("T2", self._t2(candidate, f)),
            ("T3", self._t3(candidate, f, self.l5)),
            ("T6", self._t6(candidate, f)),
        ):
            if err:
                issues.append(f"{name}: {err}")

        cust = candidate.get("customer")
        if cust is not None:
            subj = cust.get("subject", "").strip()
            body = cust.get("body", "").strip()
            whole = subj + "\n" + body
            if not subj or not body:
                issues.append("FORMAT: empty subject or body")
            if len(subj) > SUBJECT_MAX_CHARS:
                issues.append(f"LENGTH: subject is {len(subj)} chars (max {SUBJECT_MAX_CHARS})")
            mentions = whole.count(f["merchant"])
            if mentions > MAX_MERCHANT_MENTIONS:
                issues.append(
                    f"DECISION70: merchant '{f['merchant']}' appears {mentions} times (max {MAX_MERCHANT_MENTIONS})"
                )
            if cause == "neutral":
                leaks = [p.pattern for p in NEUTRAL_CAUSE_LEAKS if p.search(whole)]
                if leaks:
                    issues.append(f"CAUSE_LEAK: neutral email leaked cause pattern(s) {leaks}")

            action = f["chosen_name"]
            scoped_nums = set(_numbers_in_values(_action_facts(f, action, tone)))
            out_of_scope_nums = sorted(
                {m.replace(",", "") for m in _NUM_RE.findall(whole)} - scoped_nums
            )
            if out_of_scope_nums:
                issues.append(
                    f"ACTION_SCOPE_NUM: numbers {out_of_scope_nums} are not allowed for action '{action}'"
                )
            if action != "small_discount":
                for pat in (r"\bdiscount\b", r"%", r"\bsavings?\b"):
                    if re.search(pat, whole, re.I):
                        issues.append(
                            f"ACTION_LEAK: unauthorized discount wording ({pat}) for '{action}'"
                        )
            if action != "grace_period" and re.search(r"\bgrace\s+period\b", whole, re.I):
                issues.append(f"ACTION_LEAK: unauthorized grace period wording for '{action}'")
            if action != "payment_method_update_prompt" and f["update_link"] in whole:
                issues.append(f"ACTION_LEAK: unauthorized update link for '{action}'")
            if (action != "email" or tone != "urgent") and re.search(
                r"\b(?:days?\s+(?:left|remaining)|access\s+ends\s+in)\b", whole, re.I
            ):
                issues.append(
                    f"ACTION_LEAK: non-urgent cutoff countdown wording for '{action}' ({tone})"
                )

        note = candidate.get("agent_note")
        if note is not None and not note.get("text", "").strip():
            issues.append("FORMAT: empty agent_note text")

        return issues

    def _seed_for(self, decision_id: str) -> int:
        return int(hashlib.sha256(decision_id.encode("utf-8")).hexdigest()[:8], 16)

    def _cache_key(self, decision_id: str, f: dict[str, Any], tone: str, cause: str) -> str:
        payload = json.dumps(
            {
                "v": PROMPT_VERSION,
                "model": self.model,
                "decision_id": decision_id,
                "tone": tone,
                "cause": cause,
                "facts": f,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_llm(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        seed: int,
    ) -> dict[str, Any]:
        if self._prompt_fn is not None:
            return self._prompt_fn(messages, schema, seed)
        return self.client.complete_json(messages, schema, temperature=0.0, seed=seed)

    def render_with_meta(self, record_json: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        baseline = self._base_render(record_json, self.cfg, self.l5, self.pb)
        action = baseline["chosen_arm_name"]
        need_customer = action in self._customer_actions
        need_agent = action in self._agent_actions

        if not need_customer and not need_agent:
            return baseline, {
                "backend": "template",
                "reason": "no_customer_or_agent_text",
                "model": None,
                "cache_hit": False,
                "attempts": 0,
                "violations": [],
            }

        f = self._facts(record_json, self.cfg, self.l5)
        tone = self._tone_of(f, self.l5)
        cause = self._cause_band(f, self.l5)
        cache_key = self._cache_key(record_json["decision_id"], f, tone, cause)

        cached = self.cache.get(cache_key)
        if cached is not None:
            out, meta = cached
            meta["cache_hit"] = True
            return out, meta

        seed = self._seed_for(record_json["decision_id"])

        if need_customer:
            allowed_nums = _numbers_in_values(_action_facts(f, action, tone))
            messages = _customer_messages(f, tone, cause, allowed_nums)
            schema = CUSTOMER_SCHEMA
        else:
            allowed_nums = sorted(self._allowed_numbers(f))
            derived_vals = self._derived(f, self.pb.bank)
            messages = _agent_note_messages(f, derived_vals, allowed_nums)
            schema = AGENT_NOTE_SCHEMA

        last_violations: list[str] = []
        fallback_reason: str | None = None
        max_attempts = 2  # initial draft + 1 violation-feedback repair retry

        for attempt in range(1, max_attempts + 1):
            try:
                raw = self._call_llm(messages, schema, seed)
            except CloudflareAIError as exc:
                fallback_reason = str(exc)
                break

            candidate = dict(baseline)
            if need_customer:
                candidate["customer"] = {
                    "channel": "email",
                    "tone": tone,
                    "cause_band": cause,
                    "template_ids": [],  # empty: no phrase-bank sentence used (keeps T1 valid)
                    "subject": str(raw.get("subject", "")).strip(),
                    "body": str(raw.get("body", "")).strip(),
                }
            else:
                candidate["agent_note"] = {
                    "template_ids": [],
                    "text": str(raw.get("text", "")).strip(),
                }

            violations = self._validate(candidate, f, tone, cause)
            if not violations:
                meta = {
                    "backend": "cloudflare",
                    "model": self.model,
                    "cache_hit": False,
                    "attempts": attempt,
                    "fallback_reason": None,
                    "violations": [],
                    "prompt_version": PROMPT_VERSION,
                }
                self.cache.put(cache_key, candidate, meta)
                return candidate, meta

            last_violations = violations
            messages = messages + [
                {"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)},
                {
                    "role": "user",
                    "content": (
                        "Your draft failed deterministic compliance checks:\n- "
                        + "\n- ".join(violations)
                        + "\nFix every issue above and return ONLY the corrected JSON."
                    ),
                },
            ]

        meta = {
            "backend": "template_fallback",
            "model": self.model,
            "cache_hit": False,
            "attempts": max_attempts if fallback_reason is None else 1,
            "fallback_reason": fallback_reason or "validation_failed",
            "violations": last_violations,
            "prompt_version": PROMPT_VERSION,
        }
        return baseline, meta

    def render(self, record_json: dict[str, Any]) -> dict[str, Any]:
        words, _ = self.render_with_meta(record_json)
        return words