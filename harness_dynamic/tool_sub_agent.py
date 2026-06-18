"""
Sub-agent tool: delegates research sub-tasks to independent agents
with search and visit capabilities. In harness_dynamic, submitted sub-tasks
are run with staged budget allocation: each branch starts with a small probe
budget, is evaluated by a Branch Judge, and only promising branches receive
additional budget (up to a hard cap). Solved branches return unused budget to
the main agent for verification.

Supports four mode combinations via environment variables:
  Main API  + Sub API   : MODEL_MODE=api,   SUB_AGENT_MODE=api
  Main API  + Sub Local : MODEL_MODE=api,   SUB_AGENT_MODE=local
  Main Local + Sub Local: MODEL_MODE=local,  SUB_AGENT_MODE=local
  Main Local + Sub API  : MODEL_MODE=local,  SUB_AGENT_MODE=api
"""

import json
import json5
import os
import re
import time
import random
import datetime
import threading
import itertools
import requests
from copy import deepcopy
from typing import Optional, Union

from openai import (
    OpenAI,
    APIError,
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    RateLimitError,
)
from qwen_agent.tools.base import BaseTool, register_tool

from hermes_w_py_parser import parse_tool_call_blocks
from prompt import (
    SUB_AGENT_OPENAI_TOOLS,
    render_sub_agent_system_prompt,
)

# =============================================================================
# Environment variables
# =============================================================================

SUB_AGENT_MODE = os.getenv('SUB_AGENT_MODE', os.getenv('MODEL_MODE', 'local'))
SUB_AGENT_MODEL = os.getenv('SUB_AGENT_MODEL', '')
SUB_AGENT_MAX_CONTEXT_TOKENS = int(os.getenv('SUB_AGENT_MAX_CONTEXT_TOKENS', 32768))
SUB_AGENT_MAX_GENERATION_TOKENS = int(os.getenv('SUB_AGENT_MAX_GENERATION_TOKENS', 8192))
SUB_AGENT_MAX_LLM_CALLS = int(os.getenv('SUB_AGENT_MAX_LLM_CALLS', 20))
SUB_AGENT_TIMEOUT_MINUTES = int(os.getenv('SUB_AGENT_TIMEOUT_MINUTES', 30))
SUB_AGENT_TEMPERATURE = float(os.getenv('SUB_AGENT_TEMPERATURE', '0.85'))
SUB_AGENT_TOP_P = float(os.getenv('SUB_AGENT_TOP_P', '0.95'))
SUB_AGENT_PRESENCE_PENALTY = float(os.getenv('SUB_AGENT_PRESENCE_PENALTY', '1.1'))
TEMPLATE = os.getenv('TEMPLATE', 'qwen3')


def _env_bool(name, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.lower() in ('1', 'true', 'yes', 'on')


# Branch staging — staged probe + Branch Judge dynamic budget allocation
BRANCH_PROBE_BUDGET = int(os.getenv('BRANCH_PROBE_BUDGET', '5'))
BRANCH_ADDITIONAL_BUDGET = int(os.getenv('BRANCH_ADDITIONAL_BUDGET', '3'))
BRANCH_MAX_TOTAL_BUDGET = int(os.getenv('BRANCH_MAX_TOTAL_BUDGET', '16'))
BRANCH_JUDGE_ENABLE = _env_bool('BRANCH_JUDGE_ENABLE', True)
BRANCH_JUDGE_MAX_TOKENS = int(os.getenv('BRANCH_JUDGE_MAX_TOKENS', '4096'))
BRANCH_JUDGE_JSON_RETRY = _env_bool('BRANCH_JUDGE_JSON_RETRY', True)
BRANCH_JUDGE_MODEL_NAME = os.getenv('BRANCH_JUDGE_MODEL_NAME', '')


def _parse_endpoints(spec: str):
    out = []
    for raw in (spec or "").split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"SUB_AGENT_ENDPOINTS item missing port: {item!r}")
        host, port = item.rsplit(":", 1)
        out.append((host.strip(), int(port)))
    return out


_DEFAULT_ENDPOINTS = [("127.0.0.1", p) for p in (6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008)]
_ENDPOINTS = _parse_endpoints(os.getenv("SUB_AGENT_ENDPOINTS", "")) or _DEFAULT_ENDPOINTS
_endpoint_cycle = itertools.cycle(_ENDPOINTS)
_endpoint_lock = threading.Lock()

SUB_AGENT_MODEL_HF = os.getenv(
    'SUB_AGENT_MODEL_HF', 'Qwen/Qwen3-30B-A3B')
SUB_AGENT_TOKENIZE_RETRIES = int(os.getenv('SUB_AGENT_TOKENIZE_RETRIES', 10))
SUB_AGENT_TOKENIZE_TIMEOUT = float(os.getenv('SUB_AGENT_TOKENIZE_TIMEOUT', '5'))

_HF_TOKENIZER = None
_HF_TOKENIZER_LOCK = threading.Lock()
_MAX_MODEL_LEN_CACHE = None


def _get_hf_tokenizer():
    global _HF_TOKENIZER
    if _HF_TOKENIZER is None:
        with _HF_TOKENIZER_LOCK:
            if _HF_TOKENIZER is None:
                from transformers import AutoTokenizer
                print(f"[SubAgent] Loading HF tokenizer for fallback: {SUB_AGENT_MODEL_HF}")
                _HF_TOKENIZER = AutoTokenizer.from_pretrained(
                    SUB_AGENT_MODEL_HF, trust_remote_code=True)
    return _HF_TOKENIZER


def _count_via_local_tokenizer(messages, tools=None):
    tok = _get_hf_tokenizer()
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if tools is not None:
        kwargs["tools"] = tools
    prompt_str = tok.apply_chat_template(messages, **kwargs)
    return len(tok(prompt_str, add_special_tokens=False).input_ids)


def count_messages_tokens(messages, tools=None):
    """Count tokens via vLLM /tokenize; fall back to the local HF tokenizer."""
    global _MAX_MODEL_LEN_CACHE
    payload = {
        "messages": messages,
        "add_generation_prompt": True,
        "add_special_tokens": False,
    }
    if tools is not None:
        payload["tools"] = tools
    last_err = None
    for attempt in range(SUB_AGENT_TOKENIZE_RETRIES):
        with _endpoint_lock:
            host, port = next(_endpoint_cycle)
        try:
            r = requests.post(
                f"http://{host}:{port}/tokenize",
                json=payload,
                timeout=SUB_AGENT_TOKENIZE_TIMEOUT,
            )
            r.raise_for_status()
            body = r.json()
            max_model_len = int(body["max_model_len"])
            _MAX_MODEL_LEN_CACHE = max_model_len
            return int(body["count"]), max_model_len
        except Exception as e:
            last_err = e
            if attempt < SUB_AGENT_TOKENIZE_RETRIES - 1:
                time.sleep(min(0.2 * (2 ** attempt), 2.0))
    print(f"[SubAgent] /tokenize failed after {SUB_AGENT_TOKENIZE_RETRIES} "
          f"attempts (last: {type(last_err).__name__}: {last_err}); "
          f"falling back to local HF tokenizer")
    return _count_via_local_tokenizer(messages, tools=tools), (
        _MAX_MODEL_LEN_CACHE or SUB_AGENT_MAX_CONTEXT_TOKENS)

FORCE_ANSWER_PROMPT = (
    "You have reached the limit for this sub-task. Stop making tool calls "
    "and emit your final delivery turn now: a single <report>...</report> "
    "block, formatted exactly as the system instructions require (with inline "
    "citations [n] and a References section at the end of the <report>). Be "
    "honest about uncertainty; prefer to say less than to include incorrect "
    "claims."
)

# Sentinel returned by _call_llm_* when the LLM retry loop is fully exhausted.
# Downstream (_run_structured / _run_xml) must detect this and mark the
# sub-agent's status as 'error' rather than 'completed'.
_LLM_FAILURE_SENTINEL = "LLM call failed after all retries."
_NO_REPORT_SENTINEL = "(Sub-agent returned no usable content.)"


_REPORT_RE = re.compile(r"<\s*report\s*>(.*?)<\s*/\s*report\s*>",
                        re.IGNORECASE | re.DOTALL)
_DSML_MARKER_RE = re.compile(r"<\s*[|｜]{2}\s*DSML\s*[|｜]{2}.*?>",
                             re.IGNORECASE | re.DOTALL)
_RAW_REPORT_HINT_RE = re.compile(
    r"\b(References|Summary|Conclusion|Findings|Evidence|Answer)\b|"
    r"(参考|引用|结论|证据|答案)",
    re.IGNORECASE,
)
_REPORT_KEYS = {
    "report", "final_report", "final", "answer", "content", "text",
    "summary", "findings",
}


def _strip_dsml_markers(text):
    text = (text or "").replace("｜", "|")
    text = _DSML_MARKER_RE.sub("", text)
    for tag in (
            "<tool_calls>", "</tool_calls>", "<tool_call>", "</tool_call>",
            "<function_call>", "</function_call>"):
        text = text.replace(tag, "")
    return text.strip()


def _iter_json_objects(text):
    """Yield likely JSON object substrings from raw model text."""
    depth = 0
    start = None
    in_str = False
    quote = ""
    escape = False
    for idx, ch in enumerate(text or ""):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                in_str = False
            continue
        if ch in ("'", '"'):
            in_str = True
            quote = ch
            continue
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start:idx + 1]
                start = None


def _first_report_like_string(obj):
    """Find a report payload inside parsed DSML/tool-call JSON."""
    if isinstance(obj, str):
        if len(obj.strip()) >= 120 or _RAW_REPORT_HINT_RE.search(obj):
            return obj.strip()
        return ""
    if isinstance(obj, list):
        for item in obj:
            found = _first_report_like_string(item)
            if found:
                return found
        return ""
    if not isinstance(obj, dict):
        return ""

    name = str(obj.get("name") or obj.get("function") or "").lower()
    for key, value in obj.items():
        key_l = str(key).lower()
        if key_l == "arguments" and isinstance(value, str):
            try:
                value = json5.loads(value)
            except Exception:
                pass
        if key_l in _REPORT_KEYS or "report" in key_l:
            found = _first_report_like_string(value)
            if found:
                return found
        if name and ("report" in name or "answer" in name):
            found = _first_report_like_string(value)
            if found:
                return found
    for value in obj.values():
        found = _first_report_like_string(value)
        if found:
            return found
    return ""


def _looks_like_raw_final(text):
    text = _strip_dsml_markers(text)
    if not text or text == _LLM_FAILURE_SENTINEL:
        return False
    lowered = text.lower()
    if "<tool_call>" in text or "</tool_call>" in text:
        return False
    if "tool_calls" in lowered or ("arguments" in lowered and "name" in lowered):
        return False
    if len(text) >= 240:
        return True
    return bool(_RAW_REPORT_HINT_RE.search(text) and len(text) >= 80)


def _extract_final_report(text):
    """Return (content, parse_status). parse_status starts with ok/raw/missing."""
    text = (text or "").strip()
    if not text:
        return "", "missing_empty"

    match = _REPORT_RE.search(text)
    if match:
        return match.group(1).strip(), "ok_report_tag"

    normalized = _strip_dsml_markers(text)
    match = _REPORT_RE.search(normalized)
    if match:
        return match.group(1).strip(), "ok_dsml_report_tag"

    for blob in _iter_json_objects(normalized):
        try:
            parsed = json5.loads(blob)
        except Exception:
            continue
        candidate = _first_report_like_string(parsed)
        if candidate:
            inner, inner_status = _extract_final_report(candidate)
            if inner_status.startswith("ok_"):
                return inner, "ok_dsml_" + inner_status[3:]
            return candidate, "ok_dsml_report_field"

    if _looks_like_raw_final(normalized):
        return normalized, "raw_final_without_report"
    return "", "missing_report"


def _extract_report_or_sentinel(text):
    report, parse_status = _extract_final_report(text)
    if parse_status.startswith(("ok_", "raw_")):
        return report
    return _NO_REPORT_SENTINEL


def _append_user_prompt(messages, prompt):
    """Append prompt as a user turn, merging with the prior user if present."""
    if messages and messages[-1].get("role") == "user":
        content = messages[-1].get("content") or ""
        messages[-1]["content"] = (content.rstrip() + "\n" + prompt).strip()
        return
    messages.append({"role": "user", "content": prompt})


def _clip_text(text, limit=1600):
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def _json_from_text(text):
    """Legacy JSON extraction — keep for non-judge callers that don't need robustness."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find('{')
    end = text.rfind('}')
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            return None
    return None


def _json_from_text_robust(text):
    """Extract JSON from model output, handling common format variations.

    Only uses content — never falls back to reasoning_content (CoT text is
    never valid JSON — UPDATE_PLAN.md §5.3 Bug 2).
    """
    if not text or not text.strip():
        return None
    text = text.strip()

    # 1. Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # 2. Try extracting from markdown code block
    md_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if md_match:
        try:
            return json.loads(md_match.group(1))
        except Exception:
            pass

    # 3. Try extracting outermost {...}
    start = text.find('{')
    end = text.rfind('}')
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass

    return None


# =============================================================================
# Branch Judge — evaluates sub-agent after probe budget is exhausted
# =============================================================================

_BRANCH_JUDGE_SYSTEM_PROMPT = """You are a branch evaluator for a staged deep-search system.

A sub-agent (branch) has just exhausted its current budget stage. Your job is to
decide whether the main agent should invest MORE budget in this branch, STOP it,
or mark it as SOLVED.

The DEFAULT decision is PRUNE (stop). Only choose PROMISING when there is
concrete evidence that continuing will yield useful new information. Only choose
SOLVED when the branch has already gathered enough to fully answer its
sub-question.

Decision criteria:

PROMISING — choose when:
- The branch has found new, specific evidence (named entities, dates, citations,
  source names, verifiable facts).
- Search results are yielding incrementally new information.
- The branch is actively cross-checking multiple independent sources.
- The direction is correct and progress is being made, even if slowly.

PRUNE — choose when:
- No new evidence has been found (only generic summaries, no specific entities).
- The branch is repeating the same or near-identical queries.
- The branch has clearly drifted away from its assigned task.
- Tool calls are failing repeatedly with no strategy adjustment.
- Only vague/generic content without concrete findings.

SOLVED — choose when:
- The branch has collected sufficient evidence to completely answer its
  sub-question.
- No further searching is needed; the answer is clear and well-supported.
- The remaining work is just formatting/presentation, not evidence gathering.

Return strict JSON only, with this schema:
{
  "decision": "PROMISING | PRUNE | SOLVED",
  "confidence": 0.0,
  "has_new_evidence": true,
  "evidence_summary": "Brief summary of evidence found so far (1-3 sentences).",
  "reason": "Concise explanation for the decision."
}"""


def _normalize_branch_decision(raw):
    """Normalize raw Branch Judge output into a structured dict.

    Default decision is PRUNE — when the judge output is unparseable we stop
    the branch rather than burning more budget."""
    if not isinstance(raw, dict):
        return {
            "decision": "PRUNE",
            "confidence": 0.0,
            "has_new_evidence": False,
            "evidence_summary": "",
            "reason": "Judge did not return valid JSON; defaulting to PRUNE.",
        }
    decision = str(raw.get("decision", "PRUNE")).upper()
    if decision not in ("PROMISING", "PRUNE", "SOLVED"):
        decision = "PRUNE"
    try:
        confidence = float(raw.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    has_new_evidence = bool(raw.get("has_new_evidence", False))
    if isinstance(has_new_evidence, str):
        has_new_evidence = has_new_evidence.lower() in ("1", "true", "yes")
    return {
        "decision": decision,
        "confidence": confidence,
        "has_new_evidence": bool(has_new_evidence),
        "evidence_summary": str(raw.get("evidence_summary", "")),
        "reason": str(raw.get("reason", "")),
    }


def _call_branch_judge(client, model, is_api, question, goal, prompt_text,
                       max_total_budget, calls_used, searched_queries,
                       messages, max_tokens=None):
    """Call the Branch Judge to decide whether to continue investing in a branch.

    Key fixes from UPDATE_PLAN.md §5.4:
    - Detects finish_reason=="length" (Bug 1 — was silently ignored)
    - Uses _json_from_text_robust on content only (Bug 2 — no harmful
      reasoning_content fallback)
    - Defaults to PRUNE on parse failure
    - max_tokens defaults to BRANCH_JUDGE_MAX_TOKENS (4096, not 1024)
    """
    max_tokens = max_tokens or BRANCH_JUDGE_MAX_TOKENS

    # Compact recent messages for the judge context
    compact_msgs = []
    for msg in (messages or [])[-8:]:
        item = {"role": msg.get("role", "")}
        content = msg.get("content")
        if content:
            item["content"] = _clip_text(content, 1400)
        if msg.get("tool_calls"):
            item["tool_calls"] = msg.get("tool_calls")
        compact_msgs.append(item)

    payload = {
        "main_question": question,
        "sub_agent_goal": goal,
        "sub_agent_prompt": prompt_text,
        "max_total_budget": max_total_budget,
        "llm_calls_used": calls_used,
        "search_queries": list(searched_queries or []),
        "recent_messages": compact_msgs,
    }
    user_prompt = (
        "Evaluate this sub-agent branch after its current budget stage has "
        "been exhausted. Decide whether to invest more budget (PROMISING), "
        "stop it (PRUNE), or mark it as complete (SOLVED).\n"
        "DEFAULT to PRUNE — only choose PROMISING if there is clear evidence "
        "of progress and continuing is likely to yield useful new information.\n\n"
        f"Context JSON:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    judge_messages = [
        {"role": "system", "content": _BRANCH_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    base_sleep = 1
    raw_output = ""
    for attempt in range(5):
        try:
            params = {
                "model": model,
                "messages": judge_messages,
                "max_tokens": max_tokens,
                "temperature": 0.3,
            }
            if not is_api:
                params["top_p"] = 0.95
                params["logprobs"] = True

            response = client.chat.completions.create(**params)
            msg_obj = response.choices[0].message
            finish_reason = response.choices[0].finish_reason
            resp_content = msg_obj.content or ""

            # Bug 1 fix: detect truncation (UPDATE_PLAN.md §5.4.1)
            if finish_reason == "length":
                print(f"[branch_judge] WARNING: output truncated "
                      f"(max_tokens={max_tokens}), "
                      f"content_len={len(resp_content)}")

            # Bug 2 fix: only parse content, never reasoning (UPDATE_PLAN.md §5.4.2)
            raw = _json_from_text_robust(resp_content)
            if raw is not None:
                decision = _normalize_branch_decision(raw)
                print(f"[branch_judge] decision={decision['decision']} "
                      f"confidence={decision['confidence']:.2f} "
                      f"has_new_evidence={decision['has_new_evidence']} "
                      f"reason={decision['reason'][:200]}")
                return decision

            # JSON parse failed — retry once with stricter prompt
            if BRANCH_JUDGE_JSON_RETRY and attempt == 0:
                print(f"[branch_judge] JSON parse failed on attempt 1, "
                      f"retrying with stricter prompt. "
                      f"content_preview={(resp_content or '')[:150]}")
                raw_output = (resp_content or "")[:300]
                judge_messages.append(
                    {"role": "assistant", "content": raw_output}
                )
                judge_messages.append(
                    {"role": "user",
                     "content": "You MUST output ONLY valid JSON. "
                                "No markdown, no explanation, no other text. "
                                "Start your response with { and end with }."}
                )
                continue

            print(f"[branch_judge] attempt {attempt + 1}: JSON parse failed, "
                  f"content_preview={(resp_content or '')[:200]}")

        except Exception as e:
            print(f"[branch_judge] attempt {attempt + 1} error: "
                  f"{type(e).__name__}: {e}")
            if attempt < 4:
                time.sleep(min(base_sleep * (2 ** attempt), 10))

    print("[branch_judge] All attempts exhausted; defaulting to PRUNE.")
    return _normalize_branch_decision(None)


# =============================================================================
# Trajectory logging — single append-only jsonl; one line per sub-agent run
# =============================================================================

_TRAJECTORY_LOCK = threading.Lock()


def _trajectory_log_path():
    """Return the path of the single append-only sub-agent trajectory log."""
    output_base = os.environ.get('OUTPUT_PATH', './results')
    model_path = os.environ.get('MODEL_PATH', 'model')
    model_name = os.path.basename(model_path.rstrip('/')) or 'model'
    experiment = os.environ.get('EXPERIMENT_NAME', '')
    dirname = f"{model_name}_{experiment}" if experiment else model_name
    return os.path.join(output_base, dirname, 'subagent_trajectories.jsonl')


def _write_trajectory(record):
    """Append one sub-agent run record as a single jsonl line.

    Safe under both intra-process concurrency (threading.Lock) and
    cross-process concurrency (fcntl.flock). Cross-process matters because
    run_multi_react.py supports multi-process via WORLD_SIZE/RANK and
    total_splits/worker_split; records are often tens to hundreds of KB
    (much larger than PIPE_BUF), so naive O_APPEND is NOT atomic across
    processes and would interleave into corrupted jsonl lines.
    """
    try:
        line = json.dumps(record, ensure_ascii=False)
    except Exception as e:
        print(f"[subagent trajectory] serialize failed: {e}")
        return
    path = _trajectory_log_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception as e:
        print(f"[subagent trajectory] mkdir failed: {e}")
        return
    with _TRAJECTORY_LOCK:
        try:
            with open(path, 'a', encoding='utf-8') as f:
                try:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    try:
                        f.write(line + '\n')
                        f.flush()
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except (ImportError, OSError):
                    # fcntl unavailable (e.g., Windows) or filesystem does
                    # not support advisory locking (some network FS).
                    # Fall back to plain append; single-process runs are
                    # still safe via _TRAJECTORY_LOCK above.
                    f.write(line + '\n')
        except Exception as e:
            print(f"[subagent trajectory] write failed: {e}")


# =============================================================================
# SubAgent: lightweight agent loop with search + visit
# =============================================================================

class SubAgent:

    _local_clients = {}

    def __init__(self, tool_map=None, max_llm_calls=None):
        self.mode = SUB_AGENT_MODE
        self._tool_map = tool_map or {}
        self._model_uses_reasoning = False
        self._searched_queries = []
        self._llm_calls_used = 0
        self._branch_judge_calls = 0
        self.max_llm_calls = max(1, int(max_llm_calls or SUB_AGENT_MAX_LLM_CALLS))
        self._current_question = ""
        self._current_goal = ""
        self._current_prompt = ""

        if self.mode == 'api':
            self._setup_api()

        print(f"[SubAgent] Initialized: mode={self.mode}, template={TEMPLATE}, "
              f"context={SUB_AGENT_MAX_CONTEXT_TOKENS}, max_calls={self.max_llm_calls}")

    # -----------------------------------------------------------------
    # Setup
    # -----------------------------------------------------------------

    def _setup_api(self):
        from llm_client import TokenizerRegistry, get_model_config
        self._model_config = get_model_config(SUB_AGENT_MODEL)
        api_base = os.environ.get("API_BASE_URL", "http://localhost:8000")
        api_key = os.environ.get("API_KEY", "")
        self._api_client = OpenAI(
            base_url=api_base.rstrip("/") + "/v1",
            api_key=api_key,
            timeout=600.0,
        )
        print(f"[SubAgent] API mode: model={SUB_AGENT_MODEL}")

    @classmethod
    def _get_local_client(cls, host, port):
        key = (host, port)
        if key not in cls._local_clients:
            cls._local_clients[key] = OpenAI(
                api_key="EMPTY",
                base_url=f"http://{host}:{port}/v1",
                timeout=600.0,
            )
        return cls._local_clients[key]

    @staticmethod
    def _next_endpoint():
        with _endpoint_lock:
            return next(_endpoint_cycle)

    # -----------------------------------------------------------------
    # Tool execution (with search query tracking)
    # -----------------------------------------------------------------

    def _execute_tool(self, tool_name, tool_args):
        # Hard-reject recursive sub-agent dispatch. The defensive _tool_map copy
        # in CallSubAgent.__init__ should already prevent this at lookup time,
        # but keep an explicit guard in case future wiring reintroduces it.
        if tool_name == 'call_sub_agent':
            return "Error: sub-agents cannot dispatch sub-agents (call_sub_agent is not available here)."

        # Track search queries for structured return
        if tool_name == 'search':
            query = tool_args.get('query', [])
            if isinstance(query, str):
                self._searched_queries.append(query)
            elif isinstance(query, list):
                self._searched_queries.extend(query)

        if tool_name == 'PythonInterpreter' and tool_name in self._tool_map:
            code = tool_args.get('code', '')
            return self._tool_map[tool_name].call(code)

        if tool_name in self._tool_map:
            args_copy = dict(tool_args)
            args_copy["params"] = args_copy
            return self._tool_map[tool_name].call(args_copy)
        return f"Error: Tool '{tool_name}' not available. Available: {list(self._tool_map.keys())}"

    # -----------------------------------------------------------------
    # Message helpers
    # -----------------------------------------------------------------

    def _make_assistant_msg(self, content, tool_calls=None, reasoning=None):
        msg = {"role": "assistant", "content": content or ""}
        if self._model_uses_reasoning:
            if reasoning:
                msg["reasoning_content"] = reasoning
            elif not tool_calls:
                msg["reasoning_content"] = "."
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return msg

    # -----------------------------------------------------------------
    # Result parsing (returns structured dict)
    # -----------------------------------------------------------------

    def _parse_result(self, text, messages=None, status='completed',
                      stop_reason='', parse_status='', error_type='',
                      budget_credit_reason='none'):
        content = text.strip() if text else ""
        if not content:
            content = "(Sub-agent returned no output.)"
        unused = max(0, self.max_llm_calls - int(self._llm_calls_used or 0))
        return {
            "content": content,
            "messages": list(messages) if messages is not None else [],
            "queries": list(self._searched_queries),
            "llm_calls": self._llm_calls_used,
            "status": status,
            "stop_reason": stop_reason,
            "parse_status": parse_status,
            "error_type": error_type,
            "max_llm_calls": self.max_llm_calls,
            "budget_credit": 0,
            "unused_llm_calls": unused,
            "budget_credit_reason": budget_credit_reason,
        }

    def _parse_final_delivery(self, text, messages=None, status='completed',
                              stop_reason='final_delivery',
                              missing_status=None):
        if text == _LLM_FAILURE_SENTINEL:
            return self._parse_result(
                text, messages=messages, status='error',
                stop_reason='llm_retry_exhausted',
                parse_status='missing_llm_failure',
                error_type='llm_error')

        report, parse_status = _extract_final_report(text or "")
        if parse_status.startswith(("ok_", "raw_")):
            return self._parse_result(
                report, messages=messages, status=status,
                stop_reason=stop_reason, parse_status=parse_status)

        return self._parse_result(
            _NO_REPORT_SENTINEL,
            messages=messages,
            status=missing_status or status,
            stop_reason=stop_reason,
            parse_status=parse_status,
            error_type='report_parse_error')

    def _with_budget_credit(self, result):
        """Compute budget credit for the branch staging system.

        Any unused calls are returned as credit. The staging loop in
        CallSubAgent.call() handles the accumulation and final return."""
        result["max_llm_calls"] = self.max_llm_calls
        result["branch_judge_calls"] = self._branch_judge_calls
        unused = max(0, self.max_llm_calls - int(result.get("llm_calls") or 0))
        result["unused_llm_calls"] = unused
        return result

    # -----------------------------------------------------------------
    # LLM calling: structured (API + local hermes_w_py)
    # -----------------------------------------------------------------

    def _call_llm_structured(self, client, model, messages, tools=None,
                             use_tools=True, max_tokens=None, is_api=False,
                             max_tries=50):
        """Returns (content, tool_calls, usage, reasoning, finish_reason)."""
        base_sleep = 1
        for attempt in range(max_tries):
            try:
                params = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens or SUB_AGENT_MAX_GENERATION_TOKENS,
                }

                if use_tools and tools:
                    params["tools"] = tools

                if is_api:
                    cfg = self._model_config
                    drop = cfg.get("drop_params", set())
                    if "temperature" not in drop:
                        params["temperature"] = cfg.get("force_temperature") or SUB_AGENT_TEMPERATURE
                    if "presence_penalty" not in drop:
                        params["presence_penalty"] = SUB_AGENT_PRESENCE_PENALTY
                    if "logprobs" not in drop:
                        params["logprobs"] = True
                    extra_body = cfg.get("extra_body")
                    if extra_body:
                        params["extra_body"] = extra_body
                else:
                    params["temperature"] = SUB_AGENT_TEMPERATURE
                    params["top_p"] = SUB_AGENT_TOP_P
                    params["presence_penalty"] = SUB_AGENT_PRESENCE_PENALTY
                    params["logprobs"] = True
                    params["reasoning_effort"] = "high"

                print(f"[SubAgent] LLM structured call attempt {attempt + 1}/{max_tries}")
                response = client.chat.completions.create(**params)

                msg = response.choices[0].message
                finish_reason = response.choices[0].finish_reason
                content = msg.content or ""

                tool_calls = None
                if msg.tool_calls:
                    tool_calls = [{
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    } for tc in msg.tool_calls]

                usage = {}
                if response.usage:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }

                reasoning = getattr(msg, 'reasoning_content', None)
                if reasoning is not None:
                    self._model_uses_reasoning = True

                if content or tool_calls or reasoning:
                    print(f"[SubAgent] LLM OK (pt={usage.get('prompt_tokens', '?')}, "
                          f"ct={usage.get('completion_tokens', '?')}, finish={finish_reason})")
                    return content, tool_calls, usage, reasoning, finish_reason
                else:
                    print(f"[SubAgent] Empty response attempt {attempt + 1}/{max_tries}")

            except RateLimitError as e:
                sleep = min(base_sleep * (2 ** min(attempt, 6)) + random.uniform(0, 1), 60)
                print(f"[SubAgent] RateLimit: {e}, sleeping {sleep:.1f}s")
                time.sleep(sleep)
                continue
            except BadRequestError as e:
                print(f"[SubAgent] 400 from server (non-retryable): "
                      f"{str(e)[:300]}")
                return "", None, {}, None, "exhausted"
            except (APIError, APIConnectionError, APITimeoutError) as e:
                print(f"[SubAgent] API error attempt {attempt + 1}: {e}")
            except Exception as e:
                print(f"[SubAgent] Unexpected error attempt {attempt + 1}: {e}")

            if attempt < max_tries - 1:
                sleep = min(base_sleep * (2 ** attempt) + random.uniform(0, 1), 30)
                time.sleep(sleep)

        # Exhausted all retries. Signal via finish_reason="exhausted" so
        # _run_structured marks status='error' rather than 'completed'.
        print(f"[SubAgent] All {max_tries} LLM attempts exhausted.")
        return "", None, {}, None, "exhausted"

    # -----------------------------------------------------------------
    # LLM calling: XML (local non-hermes_w_py, i.e., TEMPLATE=qwen3)
    # -----------------------------------------------------------------

    def _call_llm_xml(self, client, model, messages, max_tokens=None, max_tries=50):
        """Returns (content, prompt_tokens)."""
        base_sleep = 1
        for attempt in range(max_tries):
            try:
                params = {
                    "model": model,
                    "messages": messages,
                    "stop": ["\n<tool_response>", "<tool_response>"],
                    "temperature": SUB_AGENT_TEMPERATURE,
                    "top_p": SUB_AGENT_TOP_P,
                    "logprobs": True,
                    "max_tokens": max_tokens or SUB_AGENT_MAX_GENERATION_TOKENS,
                    "presence_penalty": SUB_AGENT_PRESENCE_PENALTY,
                    "reasoning_effort": "high",
                }

                print(f"[SubAgent] LLM XML call attempt {attempt + 1}/{max_tries}")
                response = client.chat.completions.create(**params)
                content = response.choices[0].message.content

                prompt_tokens = 0
                if response.usage:
                    prompt_tokens = response.usage.prompt_tokens

                if content and content.strip():
                    print(f"[SubAgent] LLM XML OK (pt={prompt_tokens})")
                    return content.strip(), prompt_tokens
                else:
                    print(f"[SubAgent] Empty XML response attempt {attempt + 1}")

            except BadRequestError as e:
                print(f"[SubAgent] 400 from vLLM (non-retryable): "
                      f"{str(e)[:300]}")
                return _LLM_FAILURE_SENTINEL, 0
            except (APIError, APIConnectionError, APITimeoutError) as e:
                print(f"[SubAgent] API error attempt {attempt + 1}: {e}")
            except Exception as e:
                print(f"[SubAgent] Unexpected error attempt {attempt + 1}: {e}")

            if attempt < max_tries - 1:
                sleep = min(base_sleep * (2 ** attempt) + random.uniform(0, 1), 30)
                time.sleep(sleep)

        return _LLM_FAILURE_SENTINEL, 0

    # =================================================================
    # Main entry point
    # =================================================================

    def run(self, prompt, main_model=None, question='', goal='', messages=None):
        """Run the sub-agent with the given prompt and budget.

        When `messages` is provided, the sub-agent continues from those
        messages instead of building a fresh conversation. This is used by
        the branch staging loop when a PROMISING branch gets additional
        budget — the new SubAgent instance picks up where the previous one
        left off, so the agent sees the full accumulated context.
        """
        self._searched_queries = []
        self._llm_calls_used = 0
        self._branch_judge_calls = 0
        self._current_question = question or ""
        self._current_goal = goal or ""
        self._current_prompt = prompt or ""
        start_time = time.time()

        preview = prompt.replace('\n', ' ')[:200]
        if messages:
            print(f"[SubAgent] Continuing task ({self.mode}) with "
                  f"{len(messages)} existing messages, max_calls={self.max_llm_calls}")
        else:
            print(f"[SubAgent] Starting task ({self.mode}): {preview}...")

        if self.mode == 'local':
            host, port = self._next_endpoint()
            model = SUB_AGENT_MODEL or main_model
            if not model:
                result = self._error_result("sub-agent local mode requires SUB_AGENT_MODEL or main_model.")
            else:
                client = self._get_local_client(host, port)
                print(f"[SubAgent] Local mode: endpoint={host}:{port}, model={model}, "
                      f"template={TEMPLATE}")
                result = self._run_xml(
                    client, model, prompt,
                    multi_tool=True, messages=messages)
        else:
            if not SUB_AGENT_MODEL:
                result = self._error_result(
                    "SUB_AGENT_MODEL must be set for API mode sub-agent.")
            else:
                print(f"[SubAgent] API mode: model={SUB_AGENT_MODEL}")
                result = self._run_structured(self._api_client, SUB_AGENT_MODEL,
                                              prompt, is_api=True, messages=messages)

        result['duration_ms'] = int((time.time() - start_time) * 1000)
        return self._with_budget_credit(result)

    def _error_result(self, msg):
        return {
            "content": f"Error: {msg}",
            "messages": [],
            "queries": [],
            "llm_calls": 0,
            "status": "error",
            "stop_reason": "configuration_error",
            "parse_status": "",
            "error_type": "configuration_error",
            "unused_llm_calls": 0,
            "budget_credit": 0,
            "budget_credit_reason": "none",
        }

    # =================================================================
    # Structured tool-calling loop (API + local hermes_w_py)
    # =================================================================

    def _run_structured(self, client, model, prompt, is_api=False, messages=None):
        loop_start = time.time()
        cur_date = datetime.date.today().strftime("%Y-%m-%d")

        if messages is not None:
            # Continue from existing conversation — do not rebuild
            pass
        else:
            system_prompt = render_sub_agent_system_prompt(cur_date, include_tools=False)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]

        tools = SUB_AGENT_OPENAI_TOOLS
        prompt_token_limit = SUB_AGENT_MAX_CONTEXT_TOKENS - SUB_AGENT_MAX_GENERATION_TOKENS
        num_calls = self.max_llm_calls
        round_num = 0

        while num_calls > 0:
            if time.time() - loop_start > SUB_AGENT_TIMEOUT_MINUTES * 60:
                print(f"[SubAgent] Timeout after {SUB_AGENT_TIMEOUT_MINUTES} min")
                return self._force_answer_structured(
                    messages, client, model, is_api, status='timeout')

            round_num += 1
            num_calls -= 1
            messages_before = deepcopy(messages)

            content, tool_calls, usage, reasoning, finish_reason = \
                self._call_llm_structured(
                    client, model, messages, tools=tools, is_api=is_api)
            self._llm_calls_used += 1

            tc_info = f" [+{len(tool_calls)} tool_calls]" if tool_calls else ""
            print(f"[SubAgent] Round {round_num}: "
                  f"{(content or '')[:200]}"
                  f"{'...' if content and len(content) > 200 else ''}"
                  f"{tc_info}")

            pt = usage.get("prompt_tokens", 0)
            if pt >= prompt_token_limit or finish_reason == "length":
                print(f"[SubAgent] Token limit hit (pt={pt}/{prompt_token_limit}, "
                      f"finish={finish_reason}). Rolling back.")
                return self._force_answer_structured(
                    messages_before, client, model, is_api, status='token_limit')

            messages.append(self._make_assistant_msg(
                content, tool_calls=tool_calls, reasoning=reasoning))

            if not tool_calls:
                final = content or reasoning or ""
                if finish_reason == "exhausted":
                    return self._parse_final_delivery(
                        final, messages=messages, status='error',
                        stop_reason='llm_retry_exhausted',
                        missing_status='error')
                return self._parse_final_delivery(
                    final, messages=messages, status='completed',
                    stop_reason='normal_no_tool_final',
                    missing_status='error')

            for tc in tool_calls:
                tool_name = tc["function"]["name"]
                try:
                    tool_args = json.loads(tc["function"]["arguments"])
                except Exception:
                    tool_args = {}
                try:
                    result = self._execute_tool(tool_name, tool_args)
                except Exception as e:
                    result = (f"[Tool Error] {tool_name}: {type(e).__name__}: "
                              f"{e!r}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                })

            if not is_api:
                try:
                    next_input_count, max_model_len = count_messages_tokens(
                        messages, tools=tools)
                    next_limit = max_model_len - SUB_AGENT_MAX_GENERATION_TOKENS
                    if next_input_count > next_limit:
                        print(f"[SubAgent] Pre-call overflow: pt={next_input_count} "
                              f"> y-x={next_limit}. Rolling back.")
                        return self._force_answer_structured(
                            messages_before, client, model, is_api,
                            status='token_limit')
                except Exception as e:
                    print(f"[SubAgent] count_messages_tokens unrecoverable: "
                          f"{type(e).__name__}: {e}. Rolling back.")
                    return self._force_answer_structured(
                        messages_before, client, model, is_api,
                        status='token_limit')

            if num_calls <= 1:
                print("[SubAgent] Call limit approaching, forcing answer.")
                return self._force_answer_structured(
                    messages, client, model, is_api, status='max_calls')

        last = messages[-1].get("content", "") if messages else ""
        return self._parse_final_delivery(
            last, messages=messages, status='max_calls',
            stop_reason='loop_exhausted_max_calls')

    def _force_answer_structured(self, messages, client, model, is_api, status='force_answer'):
        _append_user_prompt(messages, FORCE_ANSWER_PROMPT)

        max_tokens = SUB_AGENT_MAX_GENERATION_TOKENS
        if not is_api:
            try:
                final_count, max_model_len = count_messages_tokens(messages)
                if final_count + max_tokens > max_model_len:
                    max_tokens = max(1, max_model_len - final_count - 1)
                    print(f"[SubAgent] Force-answer clamp: pt={final_count}, "
                          f"adjusted_max_tokens={max_tokens}")
            except Exception as e:
                print(f"[SubAgent] Force-answer count_messages_tokens failed: "
                      f"{type(e).__name__}: {e}. Using default max_tokens.")

        content, _, _, reasoning, _ = self._call_llm_structured(
            client, model, messages, use_tools=False, is_api=is_api,
            max_tokens=max_tokens)
        self._llm_calls_used += 1
        messages.append(self._make_assistant_msg(content, reasoning=reasoning))
        final = content or reasoning or ""
        return self._parse_final_delivery(
            final, messages=messages, status=status,
            stop_reason=f'forced_{status}')

    # =================================================================
    # XML tool-calling loop (local qwen3-style XML). One assistant turn may
    # contain multiple <tool_call> blocks; execute all and return one combined
    # tool_response message.
    # =================================================================

    def _run_xml(self, client, model, prompt, multi_tool=True, messages=None):
        loop_start = time.time()
        cur_date = datetime.date.today().strftime("%Y-%m-%d")

        if messages is not None:
            # Continue from existing conversation — do not rebuild
            pass
        else:
            system_prompt = render_sub_agent_system_prompt(cur_date, include_tools=True)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]

        prompt_token_limit = SUB_AGENT_MAX_CONTEXT_TOKENS - SUB_AGENT_MAX_GENERATION_TOKENS
        num_calls = self.max_llm_calls
        round_num = 0

        while num_calls > 0:
            if time.time() - loop_start > SUB_AGENT_TIMEOUT_MINUTES * 60:
                print(f"[SubAgent] Timeout after {SUB_AGENT_TIMEOUT_MINUTES} min")
                return self._force_answer_xml(messages, client, model, status='timeout')

            round_num += 1
            num_calls -= 1
            messages_before = [m.copy() for m in messages]

            content, prompt_tokens = self._call_llm_xml(client, model, messages)
            self._llm_calls_used += 1

            print(f"[SubAgent] Round {round_num}: "
                  f"{content[:200]}"
                  f"{'...' if len(content) > 200 else ''}")

            if prompt_tokens >= prompt_token_limit:
                print(f"[SubAgent] Token limit hit (pt={prompt_tokens}/{prompt_token_limit}). "
                      f"Rolling back.")
                return self._force_answer_xml(messages_before, client, model, status='token_limit')

            if '<tool_response>' in content:
                content = content[:content.find('<tool_response>')]

            messages.append({"role": "assistant", "content": content.strip()})

            has_tool_call = '<tool_call>' in content and '</tool_call>' in content
            if has_tool_call:
                if multi_tool:
                    parsed_blocks = parse_tool_call_blocks(content)
                    results = []
                    for blk in parsed_blocks:
                        if blk['kind'] == 'python':
                            try:
                                r = self._execute_tool('PythonInterpreter', {'code': blk['code']})
                            except Exception as e:
                                r = f"[Python Interpreter Error]: {e}"
                        elif blk['kind'] == 'json':
                            try:
                                r = self._execute_tool(blk['name'], blk['arguments'])
                            except Exception as e:
                                r = f"Error executing tool call: {e}"
                        else:  # 'bad_json'
                            r = f"Error executing tool call: {blk['error']}"
                        results.append(r)
                    combined = "\n".join(
                        f"<tool_response>\n{r}\n</tool_response>" for r in results)
                    messages.append({"role": "user", "content": combined})
                else:
                    tool_call_str = content.split('<tool_call>')[1].split('</tool_call>')[0]
                    try:
                        tc = json5.loads(tool_call_str)
                        tool_name = tc.get('name', '')
                        tool_args = tc.get('arguments', {})
                        result = self._execute_tool(tool_name, tool_args)
                    except Exception as e:
                        result = f"Error executing tool call: {e}"

                    messages.append({
                        "role": "user",
                        "content": f"<tool_response>\n{result}\n</tool_response>",
                    })
            else:
                if content == _LLM_FAILURE_SENTINEL:
                    return self._parse_final_delivery(
                        content, messages=messages, status='error',
                        stop_reason='llm_retry_exhausted',
                        missing_status='error')
                return self._parse_final_delivery(
                    content, messages=messages, status='completed',
                    stop_reason='normal_no_tool_final',
                    missing_status='error')

            try:
                next_input_count, max_model_len = count_messages_tokens(messages)
                next_limit = max_model_len - SUB_AGENT_MAX_GENERATION_TOKENS
                if next_input_count > next_limit:
                    print(f"[SubAgent] Pre-call overflow: pt={next_input_count} "
                          f"> y-x={next_limit}. Rolling back.")
                    return self._force_answer_xml(
                        messages_before, client, model, status='token_limit')
            except Exception as e:
                print(f"[SubAgent] count_messages_tokens unrecoverable: "
                      f"{type(e).__name__}: {e}. Rolling back.")
                return self._force_answer_xml(
                    messages_before, client, model, status='token_limit')

            if num_calls <= 1:
                print("[SubAgent] Call limit approaching, forcing answer.")
                return self._force_answer_xml(messages, client, model, status='max_calls')

        last = messages[-1].get("content", "") if messages else ""
        return self._parse_final_delivery(
            last, messages=messages, status='max_calls',
            stop_reason='loop_exhausted_max_calls')

    def _force_answer_xml(self, messages, client, model, status='force_answer'):
        _append_user_prompt(messages, FORCE_ANSWER_PROMPT)

        max_tokens = SUB_AGENT_MAX_GENERATION_TOKENS
        try:
            final_count, max_model_len = count_messages_tokens(messages)
            if final_count + max_tokens > max_model_len:
                max_tokens = max(1, max_model_len - final_count - 1)
                print(f"[SubAgent] Force-answer clamp: pt={final_count}, "
                      f"adjusted_max_tokens={max_tokens}")
        except Exception as e:
            print(f"[SubAgent] Force-answer count_messages_tokens failed: "
                  f"{type(e).__name__}: {e}. Using default max_tokens.")

        content, _ = self._call_llm_xml(client, model, messages, max_tokens=max_tokens)
        self._llm_calls_used += 1
        messages.append({"role": "assistant", "content": content.strip() if content else ""})
        if content == _LLM_FAILURE_SENTINEL:
            return self._parse_final_delivery(
                content, messages=messages, status='error',
                stop_reason='llm_retry_exhausted',
                missing_status='error')
        return self._parse_final_delivery(
            content or "", messages=messages, status=status,
            stop_reason=f'forced_{status}')


# =============================================================================
# Tool registration
# =============================================================================

@register_tool('call_sub_agent', allow_overwrite=True)
class CallSubAgent(BaseTool):
    name = "call_sub_agent"
    description = (
        "Dispatch research sub-tasks to independent agents. "
        "Each branch starts with a small probe budget; a Branch Judge "
        "evaluates progress and only promising branches get additional "
        "budget — unproductive ones stop early. "
        "Each agent can search the web and visit webpages. "
        "Coordinate each sub-agent as a new research collaborator joining the investigation for the first time. "
        "Make the division of labor explicit: what to investigate or verify, what evidence would be useful, "
        "and what result you need back. Then give the background needed to avoid wasted effort or the wrong target: "
        "why this sub-task matters, what is already established, what remains uncertain, which leads have been tried "
        "or ruled out, and where the weak points or contradictions are. Keep hypotheses, confirmed facts, and open gaps clearly separated. "
        "IMPORTANT: the sub-agent sees only the `prompt` field; the `goal` field is used only to label the sub-agent's response when it comes back to you."
    )
    parameters = {
        "type": "object",
        "properties": {
            "prompts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": (
                                "A concrete research assignment for one sub-agent. "
                                "State the task, expected output, useful evidence, context for the larger question, "
                                "relevant constraints, and evidence state. Every sub-agent reads only its own brief — "
                                "do NOT reduce detail in later briefs just because the first one was thorough."
                            ),
                        },
                        "goal": {
                            "type": "string",
                            "description": (
                                "A short one-line objective for this sub-task, used only to label the sub-agent's response when it returns. "
                                "The sub-agent itself does not see this field."
                            ),
                        },
                    },
                    "required": ["prompt", "goal"],
                },
                "minItems": 1,
                "description": "A list of {prompt, goal} objects. Each spawns one independent sub-agent with staged budget allocation.",
            }
        },
        "required": ["prompts"],
    }

    def __init__(self, cfg: Optional[dict] = None, tool_map: Optional[dict] = None):
        super().__init__(cfg)
        # Snapshot (do NOT store the reference): the caller (react_agent.py)
        # passes the global TOOL_MAP and then mutates it to add 'call_sub_agent'
        # itself AFTER constructing us. Keeping a reference would leak that
        # mutation into sub-agents' view, enabling recursive dispatch.
        self._tool_map = dict(tool_map) if tool_map else {}
        self.last_budget_credit = 0
        self.last_dispatch_metadata = {}

    def _result_has_usable_report(self, result):
        parse_status = str(result.get("parse_status") or "")
        if parse_status.startswith(("ok_", "raw_")):
            return True
        content = str(result.get("content") or "").strip()
        return bool(content and content != _NO_REPORT_SENTINEL and
                    result.get("error_type") != "report_parse_error")

    def call(self, params: Union[str, dict], **kwargs) -> str:
        from tool_search import ToolCallFormatError

        if not isinstance(params, dict):
            raise ToolCallFormatError(
                f"[call_sub_agent] Invalid arguments: expected an object, got {type(params).__name__}"
            )

        if "prompts" not in params:
            raise ToolCallFormatError(
                "[call_sub_agent] Invalid arguments: must provide 'prompts' array. "
                f"Received keys: {list(params.keys())}"
            )

        entries = params["prompts"]
        if not isinstance(entries, list):
            raise ToolCallFormatError(
                f"[call_sub_agent] 'prompts' must be an array, got {type(entries).__name__}"
            )
        if not entries:
            raise ToolCallFormatError(
                "[call_sub_agent] 'prompts' array is empty."
            )

        for i, e in enumerate(entries):
            if not isinstance(e, dict):
                raise ToolCallFormatError(
                    f"[call_sub_agent] Invalid item at index {i}: "
                    f"must be an object with 'prompt' and 'goal' fields. Got: {type(e).__name__}"
                )
            if "prompt" not in e or not isinstance(e["prompt"], str) or not e["prompt"].strip():
                raise ToolCallFormatError(
                    f"[call_sub_agent] Item at index {i} is missing a non-empty 'prompt' string."
                )
            if "goal" not in e or not isinstance(e["goal"], str) or not e["goal"].strip():
                raise ToolCallFormatError(
                    f"[call_sub_agent] Item at index {i} is missing a non-empty 'goal' string."
                )

        main_model = kwargs.get('model')
        question = kwargs.get('question', '')
        self.last_budget_credit = 0
        self.last_dispatch_metadata = {
            "max_total_budget": BRANCH_MAX_TOTAL_BUDGET,
            "probe_budget": BRANCH_PROBE_BUDGET,
            "additional_budget": BRANCH_ADDITIONAL_BUDGET,
            "judge_enabled": BRANCH_JUDGE_ENABLE,
            "results": [],
        }

        # Determine client/model for branch judge (shared across branches)
        if SUB_AGENT_MODE == 'api':
            api_base = os.environ.get("API_BASE_URL", "http://localhost:8000")
            api_key = os.environ.get("API_KEY", "")
            is_api = True
            main_client = OpenAI(
                base_url=api_base.rstrip("/") + "/v1",
                api_key=api_key,
                timeout=600.0,
            )
            main_sub_model = SUB_AGENT_MODEL
        else:
            is_api = False
            main_client = None
            main_sub_model = main_model

        print(f"[call_sub_agent] Dispatching {len(entries)} sub-agent(s) "
              f"with staged budget allocation "
              f"(probe={BRANCH_PROBE_BUDGET}, additional={BRANCH_ADDITIONAL_BUDGET}, "
              f"max_total={BRANCH_MAX_TOTAL_BUDGET}, judge={'on' if BRANCH_JUDGE_ENABLE else 'off'})")

        results = []
        total_reserve = 0

        for idx, entry in enumerate(entries):
            goal = entry.get("goal", "")
            prompt_text = entry.get("prompt", "")
            total_used = 0
            stage = 0
            prev_messages = None
            branch_judge_calls = 0
            final_result = None

            print(f"[call_sub_agent] Branch {idx + 1}/{len(entries)} "
                  f"\"{goal}\": starting with probe budget {BRANCH_PROBE_BUDGET}")

            while total_used < BRANCH_MAX_TOTAL_BUDGET:
                stage += 1
                remaining = BRANCH_MAX_TOTAL_BUDGET - total_used

                if stage == 1:
                    budget = min(BRANCH_PROBE_BUDGET, remaining)
                else:
                    budget = min(BRANCH_ADDITIONAL_BUDGET, remaining)

                if budget <= 0:
                    break

                # Run the sub-agent for this stage
                agent = SubAgent(tool_map=self._tool_map, max_llm_calls=budget)
                try:
                    result = agent.run(
                        prompt_text,
                        main_model=main_model,
                        question=question,
                        goal=goal,
                        messages=prev_messages,
                    )
                except Exception as e:
                    print(f"[call_sub_agent] Sub-agent {idx + 1} stage {stage} failed: {e}")
                    result = {
                        "content": f"Sub-agent error: {type(e).__name__}: {e}",
                        "messages": prev_messages or [],
                        "queries": [],
                        "llm_calls": 0,
                        "max_llm_calls": budget,
                        "budget_credit": 0,
                        "unused_llm_calls": 0,
                        "budget_credit_reason": "none",
                        "stop_reason": "runtime_exception",
                        "parse_status": "",
                        "error_type": "runtime_exception",
                        "status": "error",
                        "duration_ms": 0,
                        "branch_judge_calls": 0,
                    }
                    final_result = result
                    break

                total_used += result.get("llm_calls", 0)
                prev_messages = result.get("messages", [])
                branch_judge_calls += result.get("branch_judge_calls", 0)

                status = result.get("status", "unknown")
                result["branch_stage"] = stage
                final_result = result

                # If the sub-agent completed naturally or hit a terminal state
                if status in ("completed", "error", "timeout", "token_limit"):
                    if status == "completed":
                        result["branch_decision"] = "COMPLETED"
                        # Return unused budget from the total cap
                        unused = max(0, BRANCH_MAX_TOTAL_BUDGET - total_used)
                        if unused > 0:
                            result["budget_credit"] = unused
                            result["budget_credit_reason"] = "completed_within_total_cap"
                    print(f"[call_sub_agent] Branch {idx + 1} \"{goal}\": "
                          f"finished at stage {stage} with status={status}")
                    break

                # Budget exhausted — call Branch Judge
                print(f"[call_sub_agent] Branch {idx + 1} \"{goal}\": "
                      f"stage {stage} budget exhausted "
                      f"(used={total_used}/{BRANCH_MAX_TOTAL_BUDGET}), calling judge...")

                # Determine judge client/model
                if BRANCH_JUDGE_MODEL_NAME:
                    judge_model = BRANCH_JUDGE_MODEL_NAME
                    if is_api:
                        judge_client = main_client
                        judge_is_api = True
                    else:
                        host, port = SubAgent._next_endpoint()
                        judge_client = SubAgent._get_local_client(host, port)
                        judge_is_api = False
                else:
                    if is_api:
                        judge_client = main_client
                    else:
                        host, port = SubAgent._next_endpoint()
                        judge_client = SubAgent._get_local_client(host, port)
                    judge_model = main_sub_model
                    judge_is_api = is_api

                decision = _call_branch_judge(
                    judge_client, judge_model, judge_is_api,
                    question=question,
                    goal=goal,
                    prompt_text=prompt_text,
                    max_total_budget=BRANCH_MAX_TOTAL_BUDGET,
                    calls_used=total_used,
                    searched_queries=result.get("queries", []),
                    messages=prev_messages,
                )
                branch_judge_calls += 1

                decision_str = decision["decision"]
                result["branch_decision"] = decision_str
                result["branch_judge_decision"] = decision

                print(f"[call_sub_agent] Branch {idx + 1} \"{goal}\": "
                      f"judge → {decision_str} "
                      f"(confidence={decision['confidence']:.2f}, "
                      f"new_evidence={decision['has_new_evidence']})")

                if decision_str == "PROMISING":
                    remaining = BRANCH_MAX_TOTAL_BUDGET - total_used
                    if remaining <= 0:
                        print(f"[call_sub_agent] Branch {idx + 1}: "
                              f"PROMISING but no remaining budget — stopping.")
                        break
                    continue  # next iteration of while loop with more budget

                elif decision_str == "SOLVED":
                    result["status"] = "solved"
                    unused = max(0, BRANCH_MAX_TOTAL_BUDGET - total_used)
                    if unused > 0:
                        result["budget_credit"] = unused
                        result["budget_credit_reason"] = "solved_unused"
                    print(f"[call_sub_agent] Branch {idx + 1}: "
                          f"SOLVED — returning {unused} budget credit.")
                    break

                else:  # PRUNE
                    result["status"] = "pruned"
                    # No budget credit for pruned branches
                    result["budget_credit"] = 0
                    result["budget_credit_reason"] = "pruned_no_credit"
                    print(f"[call_sub_agent] Branch {idx + 1}: PRUNE — stopping.")
                    break

            # Post-loop: accumulate credit into reserve
            credit = int(final_result.get("budget_credit") or 0) if final_result else 0
            total_reserve += credit
            if final_result:
                final_result["branch_stage"] = stage
                final_result["branch_judge_calls"] = branch_judge_calls

            # Record metadata
            meta = {
                "goal": goal,
                "status": final_result.get("status", "unknown") if final_result else "unknown",
                "stop_reason": final_result.get("stop_reason", "") if final_result else "",
                "parse_status": final_result.get("parse_status", "") if final_result else "",
                "error_type": final_result.get("error_type", "") if final_result else "",
                "llm_calls": final_result.get("llm_calls", 0) if final_result else 0,
                "max_llm_calls": final_result.get("max_llm_calls", 0) if final_result else 0,
                "budget_credit": final_result.get("budget_credit", 0) if final_result else 0,
                "budget_credit_reason": final_result.get("budget_credit_reason", "none") if final_result else "none",
                "branch_stage": stage,
                "branch_decision": final_result.get("branch_decision", "") if final_result else "",
                "branch_judge_calls": branch_judge_calls,
                "total_llm_calls_used": total_used,
            }
            self.last_dispatch_metadata["results"].append(meta)
            if final_result:
                results.append(final_result)

            # Log trajectory
            self._log_trajectory(question, entry, final_result or {}, stage, total_used,
                                 branch_judge_calls)

        self.last_dispatch_metadata["total_reserve"] = total_reserve
        self.last_budget_credit = total_reserve
        return self._format_results(entries, results)

    @staticmethod
    def _log_trajectory(question, entry, result, stage, total_used, judge_calls):
        record = {
            "timestamp_ms": int(time.time() * 1000),
            "question": question,
            "goal": entry.get("goal", ""),
            "prompt": entry.get("prompt", ""),
            "messages": result.get("messages", []),
            "queries": result.get("queries", []),
            "llm_calls": result.get("llm_calls", 0),
            "max_llm_calls": result.get("max_llm_calls", 0),
            "unused_llm_calls": result.get("unused_llm_calls", 0),
            "budget_credit": result.get("budget_credit", 0),
            "budget_credit_reason": result.get("budget_credit_reason", "none"),
            "status": result.get("status", "unknown"),
            "stop_reason": result.get("stop_reason", ""),
            "parse_status": result.get("parse_status", ""),
            "error_type": result.get("error_type", ""),
            "duration_ms": result.get("duration_ms", 0),
            "content": result.get("content", ""),
            # Branch staging fields
            "branch_stage": stage,
            "branch_decision": result.get("branch_decision", ""),
            "branch_judge_decision": result.get("branch_judge_decision"),
            "branch_judge_calls": judge_calls,
            "total_llm_calls_used": total_used,
        }
        _write_trajectory(record)

    @staticmethod
    def _format_results(entries, results):
        """Render sub-agent reports into the string returned to the main
        agent as a tool_response.
        """
        parts = []
        total_credit = sum(int((r or {}).get("budget_credit") or 0)
                           for r in results)
        if total_credit > 0:
            parts.append(
                "[Budget recycling notice]\n"
                f"{total_credit} unused sub-agent LLM call(s) were returned "
                f"to the main agent from solved/completed branches."
            )
        for entry, result in zip(entries, results):
            goal = entry.get("goal", "").strip() or "(unspecified)"
            content = result.get("content", "").strip() or "(Sub-agent returned no output.)"
            status = result.get("status", "unknown")
            stage = result.get("branch_stage", 1)
            decision = result.get("branch_decision", "")
            calls = result.get("llm_calls", 0)
            max_calls = result.get("max_llm_calls", 0)
            credit = result.get("budget_credit", 0)

            if status == "pruned":
                reason = ""
                jd = result.get("branch_judge_decision") or {}
                if jd:
                    reason = jd.get("reason", "")
                parts.append(
                    f'A sub-agent dispatched for goal "{goal}" was pruned '
                    f'after stage {stage} ({calls}/{max_calls} LLM calls used '
                    f'this stage).\n'
                    f'Branch decision: {decision}\n'
                    f'Reason: {reason}\n\n'
                    f'Partial report:\n\n{content}'
                )
            elif status == "solved":
                parts.append(
                    f'A sub-agent dispatched for goal "{goal}" was marked '
                    f'SOLVED after stage {stage}.\n'
                    f'Budget credit returned: {credit}\n\n{content}'
                )
            else:
                parts.append(
                    f'A sub-agent dispatched for goal "{goal}" returned the following report '
                    f'(status={status}, stage={stage}, decision={decision}, '
                    f'calls={calls}/{max_calls}, credit={credit}):\n\n{content}'
                )
        return "\n\n---\n\n".join(parts)
