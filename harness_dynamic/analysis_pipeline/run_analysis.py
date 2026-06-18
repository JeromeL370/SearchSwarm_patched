import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from urllib.parse import unquote, urlparse, urlunparse

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


TOOL_NAMES = (
    "search",
    "visit",
    "google_scholar",
    "PythonInterpreter",
    "call_sub_agent",
)

URL_RE = re.compile(r"https?://[^\s\]\)>\}\"']+")
MOJIBAKE_HINTS = (
    "锟", "鍥", "瀵", "犳", "嬫", "堢", "涓", "绗", "鐨", "浠", "鏄", "€", "�",
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[A-Za-z0-9_]+")
SIMILARITY_ENGINE = None


def load_config(path):
    config_path = Path(path).resolve()
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required for YAML configs.")
        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    cfg["_config_path"] = str(config_path)
    cfg["_base_dir"] = str(config_path.parent)
    return cfg


def resolve_path(base_dir, value):
    path = Path(value)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve()


def ensure_dirs(output_dir):
    for name in ("tables", "figures", "cases"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def natural_key(path):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(path))]


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[analysis] skip invalid JSONL {path}:{line_no}: {exc}")
    return records


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{k: csv_cell(v) for k, v in row.items()} for row in rows])


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def text_tokens(value):
    text = clean_text(value).lower()
    tokens = set(WORD_RE.findall(text))
    for chunk in CJK_RE.findall(text):
        if len(chunk) == 1:
            tokens.add(chunk)
        else:
            tokens.update(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return {token for token in tokens if token.strip()}


def text_jaccard(a, b):
    return jaccard(text_tokens(a), text_tokens(b))


class TransformerSimilarityEngine:
    def __init__(self, model_name, device="auto", local_files_only=False, batch_size=16):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.batch_size = int(batch_size or 16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.model.eval()
        self.cache = {}

    def embed(self, text):
        text = clean_text(text)
        if text in self.cache:
            return self.cache[text]
        with self.torch.no_grad():
            batch = self.tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            output = self.model(**batch)
            token_embeddings = output.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            emb = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = self.torch.nn.functional.normalize(emb, p=2, dim=1)[0].detach().cpu()
        self.cache[text] = emb
        return emb

    def similarity(self, a, b):
        a = clean_text(a)
        b = clean_text(b)
        if not a or not b:
            return 0.0
        va = self.embed(a)
        vb = self.embed(b)
        return float((va * vb).sum().item())


def setup_similarity_engine(cfg):
    global SIMILARITY_ENGINE
    sim_cfg = cfg.get("semantic_similarity") or {}
    if not sim_cfg.get("enabled", False):
        SIMILARITY_ENGINE = None
        return {"enabled": False, "mode": "lexical_only"}

    model_name = sim_cfg.get("model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    # Resolve relative paths against the config's base directory so
    # from_pretrained(..., local_files_only=True) can find the model
    # regardless of CWD.
    model_path = Path(model_name)
    if not model_path.is_absolute():
        model_path = (Path(cfg["_base_dir"]) / model_path).resolve()
        model_name = str(model_path)
    try:
        SIMILARITY_ENGINE = TransformerSimilarityEngine(
            model_name=model_name,
            device=sim_cfg.get("device", "auto"),
            local_files_only=bool(sim_cfg.get("local_files_only", False)),
            batch_size=int(sim_cfg.get("batch_size", 16)),
        )
        return {
            "enabled": True,
            "mode": "transformer",
            "model": model_name,
            "device": SIMILARITY_ENGINE.device,
        }
    except Exception as exc:
        SIMILARITY_ENGINE = None
        if sim_cfg.get("fail_on_unavailable", False):
            raise
        print(f"[analysis] semantic similarity unavailable, falling back to lexical metrics: {exc}")
        return {
            "enabled": False,
            "mode": "fallback_lexical",
            "requested_model": model_name,
            "error": str(exc),
        }


def semantic_similarity(a, b):
    if SIMILARITY_ENGINE is None:
        return text_jaccard(a, b)
    return SIMILARITY_ENGINE.similarity(a, b)


def classify_question_type(question):
    q = clean_text(question)
    labels = []
    if re.search(r"几|多少|平均|相差|总共|合计|累计|速度|tokens?|金额|海拔|票房|数量|次数|几句", q, re.I):
        labels.append("numeric_or_count")
    if re.search(r"哪天|什么时候|时间|日期|几点|航班|列车|开业|成立|发布|发售", q, re.I):
        labels.append("time_or_schedule")
    if re.search(r"谁|哪位|哪个|哪一个|叫什么|品牌|学校|球员|人物|得主|国家|省|城市", q, re.I):
        labels.append("entity_identification")
    if re.search(r"B站|YouTube|视频|封面|up主|播放量|知乎|微博|社交", q, re.I):
        labels.append("media_or_social_web")
    if re.search(r"诺贝尔|格莱美|欧冠|汽车|电影|大学|音乐|小说|地铁|购物中心", q, re.I):
        labels.append("domain_specific")
    if re.search(r"比较|相较|比|最大|最早|最近|最低|第一|第二|排名", q, re.I):
        labels.append("comparison_or_extreme")
    return "|".join(labels) if labels else "other"


def mojibake_score(text):
    return sum(text.count(hint) for hint in MOJIBAKE_HINTS)


def clean_text(value):
    text = str(value or "")
    if "\\u" in text or "\\n" in text or '\\"' in text:
        try:
            text = json.loads(f'"{text}"')
        except Exception:
            pass

    best = text
    best_score = mojibake_score(text)
    for encoding in ("gbk", "cp936", "latin1"):
        try:
            candidate = text.encode(encoding).decode("utf-8")
        except Exception:
            continue
        score = mojibake_score(candidate)
        if score < best_score:
            best = candidate
            best_score = score
    if re.search(r"%[0-9A-Fa-f]{2}", best):
        best = unquote(best)
    return best


def csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, str):
        text = clean_text(value)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return re.sub(r"\n+", r"\\n", text)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def question_id(question):
    return hashlib.sha1(normalize_text(question).encode("utf-8")).hexdigest()[:16]


def item_id(value):
    try:
        return f"item_{int(value):06d}"
    except Exception:
        return f"item_{value}"


def safe_json_loads(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        loaded = json.loads(value)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def listify(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def extract_arg_values(args, *keys):
    for key in keys:
        if key in args:
            return [str(x) for x in listify(args.get(key)) if str(x).strip()]
    return []


def iter_openai_tool_calls(message):
    for tc in message.get("tool_calls") or []:
        function = tc.get("function") or {}
        name = function.get("name") or tc.get("name")
        args = safe_json_loads(function.get("arguments") or tc.get("arguments"))
        if name:
            yield name, args


def iter_xml_tool_calls(message):
    content = message.get("content") or ""
    for raw in re.findall(r"<tool_call>(.*?)</tool_call>", content, flags=re.DOTALL):
        args = safe_json_loads(raw.strip())
        name = args.get("name")
        arguments = args.get("arguments", {})
        if isinstance(arguments, str):
            arguments = safe_json_loads(arguments)
        if name:
            yield name, arguments if isinstance(arguments, dict) else {}


def iter_tool_calls(message):
    yield from iter_openai_tool_calls(message)
    yield from iter_xml_tool_calls(message)


def normalize_url(value):
    value = str(value or "").strip()
    if not value:
        return ""
    value = value.rstrip(".,;:)]}>\"'")
    parsed = urlparse(value)
    if not parsed.scheme or not parsed.netloc:
        return ""
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = unquote(re.sub(r"/+", "/", parsed.path or "/"))
    if path != "/":
        path = path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), netloc, path, "", "", ""))


def url_domain(value):
    parsed = urlparse(value)
    return parsed.netloc.lower()


def extract_urls_from_text(text):
    text = clean_text(text)
    return [normalize_url(m.group(0)) for m in URL_RE.finditer(text) if normalize_url(m.group(0))]


def final_assistant_content(messages):
    for msg in reversed(messages or []):
        if msg.get("role") == "assistant":
            return msg.get("content") or msg.get("reasoning_content") or ""
    return ""


def summarize_tool_calls_in_message(message):
    parts = []
    for name, args in iter_tool_calls(message):
        if name == "search":
            queries = extract_arg_values(args, "query", "queries")
            parts.append(f"search({'; '.join(clean_text(q) for q in queries[:3])})")
        elif name == "visit":
            urls = [normalize_url(u) for u in extract_arg_values(args, "url", "urls")]
            parts.append(f"visit({'; '.join(urls[:3])})")
        elif name == "call_sub_agent":
            prompts = args.get("prompts") or []
            goals = []
            if isinstance(prompts, list):
                for item in prompts[:3]:
                    if isinstance(item, dict):
                        goals.append(clean_text(item.get("goal", "")))
            parts.append(f"call_sub_agent({'; '.join(g for g in goals if g)})")
        else:
            parts.append(name)
    return " | ".join(parts)


def message_excerpt(text, limit=800):
    text = clean_text(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] + ("..." if len(text) > limit else "")


def build_main_aggregation_trace(messages):
    events = []
    seen_subagent_tool = False
    after_subagent = False
    for idx, msg in enumerate(messages or []):
        role = msg.get("role", "")
        content = clean_text(msg.get("content") or msg.get("reasoning_content") or "")
        tool_summary = summarize_tool_calls_in_message(msg) if role == "assistant" else ""

        if role == "assistant" and "call_sub_agent" in tool_summary:
            seen_subagent_tool = True
            events.append({
                "turn_index": idx,
                "phase": "dispatch",
                "role": role,
                "tool_summary": tool_summary,
                "content_excerpt": message_excerpt(content),
            })
            continue

        if role == "tool" and seen_subagent_tool:
            if "<report>" in content or "subagent" in content.lower() or "report" in content.lower():
                after_subagent = True
                events.append({
                    "turn_index": idx,
                    "phase": "subagent_result_observed",
                    "role": role,
                    "tool_summary": "",
                    "content_excerpt": message_excerpt(content, 1200),
                })
                continue

        if after_subagent and role == "assistant":
            phase = "main_after_subagent"
            if idx == len(messages) - 1 or "<answer>" in content or msg == next((m for m in reversed(messages or []) if m.get("role") == "assistant"), None):
                phase = "main_final_after_subagent"
            events.append({
                "turn_index": idx,
                "phase": phase,
                "role": role,
                "tool_summary": tool_summary,
                "content_excerpt": message_excerpt(content, 1200),
            })
    return events


def extract_tag(text, tag):
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text or "", flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def extract_candidate_answer(text):
    text = clean_text(text).strip()
    tagged = extract_tag(text, "answer")
    if tagged:
        return re.sub(r"\s+", " ", tagged)[:300]
    patterns = [
        r"(?:答案|结论|final answer|answer)\s*[:：]\s*([^\n。；;]+)",
        r"<report>.*?(?:答案|结论)\s*[:：]\s*([^\n。；;]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return re.sub(r"\s+", " ", match.group(1).strip())[:300]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return re.sub(r"\s+", " ", lines[-1])[:300] if lines else ""


def analyze_messages(messages):
    counts = Counter()
    queries = []
    visit_urls = []
    content_urls = []
    assistant_turns = 0
    tool_observation_turns = 0

    for msg in messages or []:
        role = msg.get("role")
        content = clean_text(msg.get("content") or "")
        content_urls.extend(extract_urls_from_text(content))
        if role == "assistant":
            assistant_turns += 1
            for name, args in iter_tool_calls(msg):
                counts["total_tool_calls"] += 1
                counts[f"{name}_calls"] += 1
                if name == "search":
                    qs = extract_arg_values(args, "query", "queries")
                    counts["search_query_count"] += len(qs)
                    queries.extend(qs)
                elif name == "google_scholar":
                    qs = extract_arg_values(args, "query", "queries")
                    counts["scholar_query_count"] += len(qs)
                    queries.extend(qs)
                elif name == "visit":
                    urls = extract_arg_values(args, "url", "urls")
                    norm_urls = [normalize_url(u) for u in urls if normalize_url(u)]
                    counts["visit_url_count"] += len(norm_urls)
                    visit_urls.extend(norm_urls)
                elif name == "call_sub_agent":
                    prompts = args.get("prompts") or []
                    if isinstance(prompts, list):
                        counts["subagent_requested_count"] += len(prompts)
                    else:
                        counts["subagent_requested_count"] += 1
        elif role == "tool":
            tool_observation_turns += 1

    for name in TOOL_NAMES:
        counts.setdefault(f"{name}_calls", 0)
    counts.setdefault("total_tool_calls", 0)
    counts.setdefault("search_query_count", 0)
    counts.setdefault("scholar_query_count", 0)
    counts.setdefault("visit_url_count", 0)
    counts.setdefault("subagent_requested_count", 0)

    return {
        "counts": counts,
        "queries": queries,
        "visit_urls": visit_urls,
        "content_urls": content_urls,
        "assistant_turns": assistant_turns,
        "tool_observation_turns": tool_observation_turns,
        "final_content": final_assistant_content(messages),
    }


def find_prediction_files(run_path):
    run_path = Path(run_path)
    scored = sorted(
        list(run_path.glob("iter*_scored.jsonl")) + list(run_path.glob("iter*/iter*_scored.jsonl")),
        key=natural_key,
    )
    if scored:
        return scored
    raw = []
    for path in list(run_path.glob("iter*.jsonl")) + list(run_path.glob("iter*/iter*.jsonl")):
        name = path.name
        if name.endswith("_scored.jsonl") or name.endswith("_judge_results.jsonl"):
            continue
        raw.append(path)
    return sorted(raw, key=natural_key)


def load_subagents(run_path):
    path = Path(run_path) / "subagent_trajectories.jsonl"
    grouped = defaultdict(list)
    if not path.exists():
        return grouped, {"exists": False, "path": str(path), "records": 0}
    records = load_jsonl(path)
    for idx, record in enumerate(records):
        qid = question_id(record.get("question", ""))
        record["_subagent_global_index"] = idx
        record["_question_id"] = qid
        grouped[qid].append(record)
    for qid, rows in grouped.items():
        for order, row in enumerate(rows, 1):
            row["_subagent_order"] = order
    return grouped, {"exists": True, "path": str(path), "records": len(records)}


def summarize_subagents(records, gold_answer="", main_prediction="", main_correct=None):
    statuses = Counter(str(r.get("status", "unknown")) for r in records)
    tool_counts = Counter()
    all_visit_urls = []
    all_content_urls = []
    all_queries = []
    subagent_rows = []
    pair_sets = []
    pair_domain_sets = []
    pair_query_texts = []
    pair_report_sets = []
    marginal_new = []
    seen = set()
    gold_norm = normalize_text(gold_answer)
    pred_norm = normalize_text(main_prediction)

    for record in records:
        messages = record.get("messages") or []
        analysis = analyze_messages(messages)
        tool_counts.update(analysis["counts"])
        all_queries.extend(analysis["queries"])
        visit_urls = analysis["visit_urls"]
        content = clean_text(record.get("content") or analysis["final_content"])
        content_urls = extract_urls_from_text(content) + analysis["content_urls"]
        report_urls = sorted(set(content_urls))
        urls = sorted(set(visit_urls))
        url_set = set(urls)
        pair_sets.append(url_set)
        pair_domain_sets.append({url_domain(u) for u in url_set if url_domain(u)})
        pair_query_texts.append(" ".join(analysis["queries"]))
        pair_report_sets.append(set(report_urls))
        new_urls = url_set - seen
        marginal_new.append(len(new_urls))
        seen.update(url_set)
        all_visit_urls.extend(visit_urls)
        all_content_urls.extend(content_urls)

        candidate = extract_candidate_answer(content)
        content_norm = normalize_text(content)
        gold_mentioned = bool(gold_norm and gold_norm in content_norm)
        prediction_mentioned = bool(pred_norm and pred_norm in content_norm)
        subagent_rows.append({
            "subagent_id": record.get("_subagent_order", ""),
            "goal": clean_text(record.get("goal", "")),
            "prompt": clean_text(record.get("prompt", "")),
            "status": record.get("status", "unknown"),
            "stop_reason": record.get("stop_reason", ""),
            "parse_status": record.get("parse_status", ""),
            "error_type": record.get("error_type", ""),
            "llm_calls": int(record.get("llm_calls") or 0),
            "max_llm_calls": int(record.get("max_llm_calls") or 0),
            "unused_llm_calls": int(record.get("unused_llm_calls") or 0),
            "budget_credit": int(record.get("budget_credit") or 0),
            "budget_credit_reason": record.get("budget_credit_reason", "none"),
            "reserve_budget_added": int(record.get("reserve_budget_added") or 0),
            "reserve_budget_used": int(record.get("reserve_budget_used") or 0),
            "budget_decay_reason": record.get("budget_decay_reason", ""),
            "budget_decay_applied": as_bool(record.get("budget_decay_applied")) is True,
            "prune_reason": clean_text(record.get("prune_reason", "")),
            "prune_confidence": float(record.get("prune_confidence") or 0),
            "prune_judge_calls": int(record.get("prune_judge_calls") or 0),
            "prune_quality": record.get("prune_quality", "none"),
            "is_bad_prune": as_bool(record.get("is_bad_prune")) is True,
            "duration_ms": int(record.get("duration_ms") or 0),
            "candidate_answer": candidate,
            "gold_answer_mentioned": gold_mentioned,
            "main_prediction_mentioned": prediction_mentioned,
            "queries": analysis["queries"],
            "queries_text": " | ".join(clean_text(q) for q in analysis["queries"]),
            "visit_urls": urls,
            "visit_urls_text": " | ".join(urls),
            "report_urls": report_urls,
            "report_urls_text": " | ".join(report_urls),
            "visit_url_count": len(visit_urls),
            "unique_visit_url_count": len(url_set),
            "unique_domain_count": len({url_domain(u) for u in url_set if url_domain(u)}),
            "report_url_count": len(report_urls),
            "new_unique_url_count": len(new_urls),
            "new_unique_urls_text": " | ".join(sorted(new_urls)),
            "content_chars": len(content),
            "content": content,
        })

    pairwise_jaccards = []
    pairwise_domain_jaccards = []
    pairwise_query_jaccards = []
    pairwise_query_semantic = []
    pairwise_report_jaccards = []
    for i in range(len(pair_sets)):
        for j in range(i + 1, len(pair_sets)):
            pairwise_jaccards.append(jaccard(pair_sets[i], pair_sets[j]))
            pairwise_domain_jaccards.append(jaccard(pair_domain_sets[i], pair_domain_sets[j]))
            pairwise_query_jaccards.append(text_jaccard(pair_query_texts[i], pair_query_texts[j]))
            pairwise_query_semantic.append(semantic_similarity(pair_query_texts[i], pair_query_texts[j]))
            pairwise_report_jaccards.append(jaccard(pair_report_sets[i], pair_report_sets[j]))

    all_domains = {url_domain(u) for u in all_visit_urls if url_domain(u)}
    return {
        "subagent_runs": len(records),
        "subagent_completed": statuses.get("completed", 0),
        "subagent_errors": statuses.get("error", 0),
        "subagent_timeout": statuses.get("timeout", 0),
        "subagent_pruned": statuses.get("pruned", 0),
        "subagent_good_pruned": sum(1 for r in records if r.get("prune_quality") == "good"),
        "subagent_bad_pruned": sum(1 for r in records if r.get("is_bad_prune")),
        "subagent_unknown_pruned": sum(
            1 for r in records
            if r.get("status") == "pruned" and
            r.get("prune_quality", "unknown") not in ("good", "bad")),
        "subagent_max_calls": statuses.get("max_calls", 0),
        "subagent_token_limit": statuses.get("token_limit", 0),
        "subagent_total_llm_calls": sum(int(r.get("llm_calls") or 0) for r in records),
        "subagent_total_unused_llm_calls": sum(int(r.get("unused_llm_calls") or 0) for r in records),
        "subagent_total_budget_credit": sum(int(r.get("budget_credit") or 0) for r in records),
        "subagent_total_reserve_budget_added": sum(int(r.get("reserve_budget_added") or 0) for r in records),
        "subagent_total_reserve_budget_used": sum(int(r.get("reserve_budget_used") or 0) for r in records),
        "subagent_budget_decay_events": sum(
            1 for r in records if as_bool(r.get("budget_decay_applied")) is True),
        "subagent_total_prune_judge_calls": sum(int(r.get("prune_judge_calls") or 0) for r in records),
        "subagent_total_duration_ms": sum(int(r.get("duration_ms") or 0) for r in records),
        "subagent_total_tool_calls": tool_counts.get("total_tool_calls", 0),
        "subagent_search_calls": tool_counts.get("search_calls", 0),
        "subagent_search_query_count": tool_counts.get("search_query_count", 0),
        "subagent_visit_calls": tool_counts.get("visit_calls", 0),
        "subagent_visit_url_count": tool_counts.get("visit_url_count", 0),
        "subagent_python_calls": tool_counts.get("PythonInterpreter_calls", 0),
        "subagent_unique_visit_url_count": len(set(all_visit_urls)),
        "subagent_unique_domain_count": len(all_domains),
        "subagent_avg_pairwise_url_jaccard": round_float(mean(pairwise_jaccards)),
        "subagent_max_pairwise_url_jaccard": round_float(max(pairwise_jaccards) if pairwise_jaccards else 0),
        "subagent_avg_pairwise_domain_jaccard": round_float(mean(pairwise_domain_jaccards)),
        "subagent_max_pairwise_domain_jaccard": round_float(max(pairwise_domain_jaccards) if pairwise_domain_jaccards else 0),
        "subagent_avg_pairwise_query_jaccard": round_float(mean(pairwise_query_jaccards)),
        "subagent_max_pairwise_query_jaccard": round_float(max(pairwise_query_jaccards) if pairwise_query_jaccards else 0),
        "subagent_avg_pairwise_query_semantic_similarity": round_float(mean(pairwise_query_semantic)),
        "subagent_max_pairwise_query_semantic_similarity": round_float(max(pairwise_query_semantic) if pairwise_query_semantic else 0),
        "subagent_avg_pairwise_report_url_jaccard": round_float(mean(pairwise_report_jaccards)),
        "subagent_max_pairwise_report_url_jaccard": round_float(max(pairwise_report_jaccards) if pairwise_report_jaccards else 0),
        "subagent_later_only_repeat_count": sum(1 for n in marginal_new[1:] if n == 0),
        "subagent_marginal_new_urls": "|".join(str(n) for n in marginal_new),
        "subagent_rows": subagent_rows,
        "subagent_visit_urls": all_visit_urls,
        "subagent_content_urls": all_content_urls,
        "subagent_queries": all_queries,
    }


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) / len(values) if values else 0.0


def round_float(value, digits=4):
    return round(float(value), digits) if isinstance(value, (int, float)) else value


def jaccard(a, b):
    a = set(a or [])
    b = set(b or [])
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"true", "correct", "1", "yes"}:
            return True
        if lower in {"false", "incorrect", "0", "no"}:
            return False
    return None


def load_run(run_cfg, config_base_dir):
    run_path = resolve_path(config_base_dir, run_cfg["path"])
    subagents_by_qid, subagent_meta = load_subagents(run_path)
    items = {}
    files = find_prediction_files(run_path)
    for file_path in files:
        iteration = file_path.stem.replace("_scored", "")
        for row_idx, item in enumerate(load_jsonl(file_path)):
            q = clean_text(item.get("question", ""))
            qid = question_id(q)
            messages = item.get("messages") or []
            main = analyze_messages(messages)
            main_aggregation_trace = build_main_aggregation_trace(messages)
            is_correct = as_bool(item.get("is_correct"))
            prediction = clean_text(item.get("prediction", ""))
            answer = clean_text(item.get("answer", ""))
            sub_summary = summarize_subagents(
                subagents_by_qid.get(qid, []),
                gold_answer=answer,
                main_prediction=prediction,
                main_correct=is_correct,
            )
            main_urls = sorted(set(main["visit_urls"]))
            sub_urls = sorted(set(sub_summary["subagent_visit_urls"]))
            main_domains = {url_domain(u) for u in main_urls if url_domain(u)}
            sub_domains = {url_domain(u) for u in sub_urls if url_domain(u)}
            main_queries_text = " ".join(main["queries"])
            sub_queries_text = " ".join(sub_summary["subagent_queries"])
            main_final_urls = sorted(set(extract_urls_from_text(main["final_content"])))
            sub_report_urls = sorted(set(sub_summary["subagent_content_urls"]))
            question_type = classify_question_type(q)
            for sub_row in sub_summary["subagent_rows"]:
                brief_text = f"{sub_row.get('goal', '')} {sub_row.get('prompt', '')}"
                sub_row["brief_question_jaccard"] = round_float(text_jaccard(q, brief_text))
                sub_row["query_question_jaccard"] = round_float(text_jaccard(q, sub_row.get("queries_text", "")))
                sub_row["brief_question_semantic_similarity"] = round_float(semantic_similarity(q, brief_text))
                sub_row["query_question_semantic_similarity"] = round_float(semantic_similarity(q, sub_row.get("queries_text", "")))
            total_llm_calls = main["assistant_turns"] + sub_summary["subagent_total_llm_calls"]
            total_tool_calls = main["counts"]["total_tool_calls"] + sub_summary["subagent_total_tool_calls"]
            items[qid] = {
                "run_name": run_cfg["name"],
                "run_type": run_cfg.get("type", ""),
                "run_path": str(run_path),
                "iteration": iteration,
                "item_index": item.get("item_index", row_idx),
                "question_id": qid,
                "question": q,
                "answer": answer,
                "question_type": question_type,
                "prediction": prediction,
                "is_correct": is_correct,
                "judgement": item.get("origin_judgement", ""),
                "termination": item.get("termination", ""),
                "main_llm_calls": main["assistant_turns"],
                "main_total_tool_calls": main["counts"]["total_tool_calls"],
                "main_search_calls": main["counts"]["search_calls"],
                "main_search_query_count": main["counts"]["search_query_count"],
                "main_visit_calls": main["counts"]["visit_calls"],
                "main_visit_url_count": main["counts"]["visit_url_count"],
                "main_python_calls": main["counts"]["PythonInterpreter_calls"],
                "main_subagent_call_batches": main["counts"]["call_sub_agent_calls"],
                "main_subagent_requested_count": main["counts"]["subagent_requested_count"],
                "main_unique_visit_url_count": len(set(main_urls)),
                "main_unique_domain_count": len(main_domains),
                "main_final_chars": len(main["final_content"]),
                "message_count": len(messages),
                "_main_aggregation_trace": main_aggregation_trace,
                "total_llm_calls": total_llm_calls,
                "total_tool_calls": total_tool_calls,
                "total_visit_url_count": len(main["visit_urls"]) + sub_summary["subagent_visit_url_count"],
                "total_unique_visit_url_count": len(set(main_urls) | set(sub_urls)),
                "main_subagent_url_jaccard": round_float(jaccard(main_urls, sub_urls)),
                "main_subagent_domain_jaccard": round_float(jaccard(main_domains, sub_domains)),
                "main_subagent_query_jaccard": round_float(text_jaccard(main_queries_text, sub_queries_text)),
                "main_subagent_query_semantic_similarity": round_float(semantic_similarity(main_queries_text, sub_queries_text)),
                "main_final_subagent_report_url_jaccard": round_float(jaccard(main_final_urls, sub_report_urls)),
                "main_final_url_count": len(main_final_urls),
                "subagent_report_url_count": len(sub_report_urls),
                "main_visit_urls": main_urls,
                **{k: v for k, v in sub_summary.items() if k not in {"subagent_rows", "subagent_visit_urls", "subagent_content_urls", "subagent_queries"}},
                "_subagent_rows": sub_summary["subagent_rows"],
                "_main_visit_urls": main_urls,
                "_subagent_visit_urls": sub_urls,
            }
    return {
        "config": run_cfg,
        "path": str(run_path),
        "files": [str(p) for p in files],
        "subagent_meta": subagent_meta,
        "items": items,
    }


def quantile(values, q):
    values = sorted(float(v) for v in values if isinstance(v, (int, float)))
    if not values:
        return 0.0
    idx = (len(values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - idx) + values[hi] * (idx - lo)


def prefixed(prefix, row, keys):
    return {f"{prefix}_{key}": row.get(key, "") for key in keys}


def build_aligned_rows(runs, baseline_name, candidate_name, thresholds):
    baseline = runs[baseline_name]["items"]
    candidate = runs[candidate_name]["items"]
    qids = sorted(set(baseline) | set(candidate), key=lambda q: (baseline.get(q) or candidate.get(q) or {}).get("item_index", 0))
    baseline_costs = [r["total_llm_calls"] for r in baseline.values()]
    easy_cutoff = quantile(baseline_costs, float(thresholds.get("easy_cost_quantile", 0.5)))
    hard_cutoff = quantile(baseline_costs, float(thresholds.get("hard_cost_quantile", 0.75)))
    over_threshold = int(thresholds.get("over_delegation_subagents", 2))
    under_threshold = int(thresholds.get("under_delegation_subagents", 0))

    rows = []
    redundancy_rows = []
    delegation_rows = []
    aggregation_rows = []
    subagent_detail_rows = []
    aggregation_trace_rows = []
    judge_input_rows = []

    base_keys = [
        "is_correct", "prediction", "termination", "main_llm_calls", "main_total_tool_calls",
        "main_search_calls", "main_search_query_count", "main_visit_calls", "main_visit_url_count",
        "total_llm_calls", "total_tool_calls", "total_unique_visit_url_count",
        "subagent_runs", "subagent_completed", "subagent_errors", "subagent_pruned",
        "subagent_good_pruned", "subagent_bad_pruned", "subagent_unknown_pruned",
        "subagent_max_calls", "subagent_token_limit", "subagent_total_llm_calls",
        "subagent_total_unused_llm_calls", "subagent_total_budget_credit",
        "subagent_total_reserve_budget_added", "subagent_total_reserve_budget_used",
        "subagent_budget_decay_events", "subagent_total_prune_judge_calls", "subagent_search_query_count",
        "subagent_visit_url_count", "main_subagent_url_jaccard",
        "main_subagent_domain_jaccard", "main_subagent_query_jaccard",
        "main_subagent_query_semantic_similarity",
        "main_final_subagent_report_url_jaccard",
        "subagent_avg_pairwise_url_jaccard", "subagent_avg_pairwise_domain_jaccard",
        "subagent_avg_pairwise_query_jaccard", "subagent_avg_pairwise_report_url_jaccard",
        "subagent_avg_pairwise_query_semantic_similarity",
        "subagent_marginal_new_urls",
    ]

    for qid in qids:
        b = baseline.get(qid, {})
        c = candidate.get(qid, {})
        question = b.get("question") or c.get("question", "")
        answer = b.get("answer") or c.get("answer", "")
        b_correct = b.get("is_correct")
        c_correct = c.get("is_correct")
        outcome = outcome_label(b_correct, c_correct)
        difficulty = difficulty_label(b_correct, b.get("total_llm_calls", 0), easy_cutoff, hard_cutoff)
        subagent_runs = int(c.get("subagent_runs") or 0)
        candidate_failed = c_correct is False
        subagent_failures = sum(int(c.get(k) or 0) for k in (
            "subagent_errors", "subagent_timeout", "subagent_bad_pruned",
            "subagent_unknown_pruned", "subagent_max_calls",
            "subagent_token_limit"))
        termination = str(c.get("termination", "")).lower()
        delegation_label = ""
        if difficulty == "easy" and subagent_runs >= over_threshold:
            delegation_label = "over_delegation"
        elif difficulty == "hard" and subagent_runs <= under_threshold:
            delegation_label = "under_delegation"
        elif subagent_runs >= over_threshold and candidate_failed and ("limit" in termination or "forced" in termination or subagent_failures > 0):
            delegation_label = "budget_failure"

        row = {
            "item_index": b.get("item_index", c.get("item_index", "")),
            "item_id": item_id(b.get("item_index", c.get("item_index", ""))),
            "question": question,
            "answer": answer,
            "question_type": c.get("question_type") or b.get("question_type") or classify_question_type(question),
            "question_id": qid,
            "outcome": outcome,
            "difficulty_proxy": difficulty,
            "swarm_delegation_label": delegation_label,
        }
        row.update(prefixed(baseline_name, b, base_keys))
        row.update(prefixed(candidate_name, c, base_keys))
        if b and c:
            row["delta_total_llm_calls"] = int(c.get("total_llm_calls") or 0) - int(b.get("total_llm_calls") or 0)
            row["delta_total_tool_calls"] = int(c.get("total_tool_calls") or 0) - int(b.get("total_tool_calls") or 0)
        rows.append(row)

        redundancy_rows.append({
            "item_index": row["item_index"],
            "item_id": row["item_id"],
            "question": question,
            "answer": answer,
            "question_type": row["question_type"],
            "question_id": qid,
            "candidate_correct": c_correct,
            "subagent_runs": subagent_runs,
            "main_unique_urls": c.get("main_unique_visit_url_count", 0),
            "subagent_unique_urls": c.get("subagent_unique_visit_url_count", 0),
            "total_unique_urls": c.get("total_unique_visit_url_count", 0),
            "main_subagent_url_jaccard": c.get("main_subagent_url_jaccard", 0),
            "main_subagent_domain_jaccard": c.get("main_subagent_domain_jaccard", 0),
            "main_subagent_query_jaccard": c.get("main_subagent_query_jaccard", 0),
            "main_subagent_query_semantic_similarity": c.get("main_subagent_query_semantic_similarity", 0),
            "main_final_subagent_report_url_jaccard": c.get("main_final_subagent_report_url_jaccard", 0),
            "subagent_avg_pairwise_url_jaccard": c.get("subagent_avg_pairwise_url_jaccard", 0),
            "subagent_max_pairwise_url_jaccard": c.get("subagent_max_pairwise_url_jaccard", 0),
            "subagent_avg_pairwise_domain_jaccard": c.get("subagent_avg_pairwise_domain_jaccard", 0),
            "subagent_max_pairwise_domain_jaccard": c.get("subagent_max_pairwise_domain_jaccard", 0),
            "subagent_avg_pairwise_query_jaccard": c.get("subagent_avg_pairwise_query_jaccard", 0),
            "subagent_max_pairwise_query_jaccard": c.get("subagent_max_pairwise_query_jaccard", 0),
            "subagent_avg_pairwise_query_semantic_similarity": c.get("subagent_avg_pairwise_query_semantic_similarity", 0),
            "subagent_max_pairwise_query_semantic_similarity": c.get("subagent_max_pairwise_query_semantic_similarity", 0),
            "subagent_avg_pairwise_report_url_jaccard": c.get("subagent_avg_pairwise_report_url_jaccard", 0),
            "subagent_max_pairwise_report_url_jaccard": c.get("subagent_max_pairwise_report_url_jaccard", 0),
            "subagent_later_only_repeat_count": c.get("subagent_later_only_repeat_count", 0),
            "subagent_marginal_new_urls": c.get("subagent_marginal_new_urls", ""),
        })

        delegation_rows.append({
            "item_index": row["item_index"],
            "item_id": row["item_id"],
            "question": question,
            "answer": answer,
            "question_id": qid,
            "baseline_correct": b_correct,
            "candidate_correct": c_correct,
            "baseline_total_llm_calls": b.get("total_llm_calls", 0),
            "candidate_total_llm_calls": c.get("total_llm_calls", 0),
            "candidate_subagent_runs": subagent_runs,
            "candidate_subagent_failures": subagent_failures,
            "difficulty_proxy": difficulty,
            "delegation_label": delegation_label,
            "outcome": outcome,
        })

        agg_tag = aggregation_tag(c, answer)
        if agg_tag:
            aggregation_rows.extend(build_aggregation_rows(qid, row["item_index"], question, answer, c, agg_tag))
        for event in c.get("_main_aggregation_trace", []):
            aggregation_trace_rows.append({
                "item_index": row["item_index"],
                "item_id": row["item_id"],
                "question": question,
                "answer": answer,
                "question_type": c.get("question_type", ""),
                "question_id": qid,
                "candidate_correct": c_correct,
                "outcome": outcome,
                "turn_index": event.get("turn_index", ""),
                "phase": event.get("phase", ""),
                "role": event.get("role", ""),
                "tool_summary": event.get("tool_summary", ""),
                "content_excerpt": event.get("content_excerpt", ""),
                "final_prediction": c.get("prediction", ""),
            })
        for sub in c.get("_subagent_rows", []):
            subagent_detail_rows.append({
                "item_index": row["item_index"],
                "item_id": row["item_id"],
                "question": question,
                "answer": answer,
                "question_id": qid,
                "candidate_correct": c_correct,
                "subagent_id": sub.get("subagent_id", ""),
                "subagent_status": sub.get("status", ""),
                "subagent_stop_reason": sub.get("stop_reason", ""),
                "subagent_parse_status": sub.get("parse_status", ""),
                "subagent_error_type": sub.get("error_type", ""),
                "subagent_goal": sub.get("goal", ""),
                "subagent_prompt": sub.get("prompt", ""),
                "subagent_queries": sub.get("queries_text", ""),
                "subagent_visit_urls": sub.get("visit_urls_text", ""),
                "subagent_new_unique_urls": sub.get("new_unique_urls_text", ""),
                "subagent_report_urls": sub.get("report_urls_text", ""),
                "subagent_candidate_answer": sub.get("candidate_answer", ""),
                "subagent_unique_visit_url_count": sub.get("unique_visit_url_count", 0),
                "subagent_unique_domain_count": sub.get("unique_domain_count", 0),
                "subagent_report_url_count": sub.get("report_url_count", 0),
                "subagent_new_unique_url_count": sub.get("new_unique_url_count", 0),
                "brief_question_jaccard": sub.get("brief_question_jaccard", 0),
                "query_question_jaccard": sub.get("query_question_jaccard", 0),
                "brief_question_semantic_similarity": sub.get("brief_question_semantic_similarity", 0),
                "query_question_semantic_similarity": sub.get("query_question_semantic_similarity", 0),
                "subagent_llm_calls": sub.get("llm_calls", 0),
                "subagent_max_llm_calls": sub.get("max_llm_calls", 0),
                "subagent_unused_llm_calls": sub.get("unused_llm_calls", 0),
                "subagent_budget_credit": sub.get("budget_credit", 0),
                "subagent_budget_credit_reason": sub.get("budget_credit_reason", ""),
                "subagent_reserve_budget_added": sub.get("reserve_budget_added", 0),
                "subagent_reserve_budget_used": sub.get("reserve_budget_used", 0),
                "subagent_budget_decay_reason": sub.get("budget_decay_reason", ""),
                "subagent_budget_decay_applied": sub.get("budget_decay_applied", False),
                "subagent_prune_reason": sub.get("prune_reason", ""),
                "subagent_prune_confidence": sub.get("prune_confidence", 0),
                "subagent_prune_judge_calls": sub.get("prune_judge_calls", 0),
                "subagent_prune_quality": sub.get("prune_quality", "none"),
                "subagent_is_bad_prune": sub.get("is_bad_prune", False),
                "subagent_duration_ms": sub.get("duration_ms", 0),
            })
            judge_input_rows.append({
                "question_id": qid,
                "item_index": row["item_index"],
                "item_id": row["item_id"],
                "question": question,
                "gold_answer": answer,
                "main_prediction": c.get("prediction", ""),
                "main_is_correct": c_correct,
                "subagent_id": sub.get("subagent_id", ""),
                "subagent_goal": sub.get("goal", ""),
                "subagent_status": sub.get("status", ""),
                "subagent_stop_reason": sub.get("stop_reason", ""),
                "subagent_parse_status": sub.get("parse_status", ""),
                "subagent_error_type": sub.get("error_type", ""),
                "subagent_prune_quality": sub.get("prune_quality", "none"),
                "subagent_is_bad_prune": sub.get("is_bad_prune", False),
                "subagent_candidate_answer": sub.get("candidate_answer", ""),
                "subagent_report": sub.get("content", ""),
            })

    return rows, redundancy_rows, delegation_rows, aggregation_rows, aggregation_trace_rows, subagent_detail_rows, judge_input_rows


def outcome_label(baseline_correct, candidate_correct):
    if baseline_correct is True and candidate_correct is True:
        return "both_correct"
    if baseline_correct is True and candidate_correct is False:
        return "baseline_correct_candidate_wrong"
    if baseline_correct is False and candidate_correct is True:
        return "baseline_wrong_candidate_correct"
    if baseline_correct is False and candidate_correct is False:
        return "both_wrong"
    return "unscored_or_missing"


def difficulty_label(correct, cost, easy_cutoff, hard_cutoff):
    if correct is True and cost <= easy_cutoff:
        return "easy"
    if correct is False or cost >= hard_cutoff:
        return "hard"
    return "medium"


def aggregation_tag(candidate_item, answer):
    if not candidate_item:
        return ""
    main_correct = candidate_item.get("is_correct")
    sub_rows = candidate_item.get("_subagent_rows", [])
    if not sub_rows:
        return ""
    gold_hits = [bool(s.get("gold_answer_mentioned")) for s in sub_rows]
    candidate_answers = {normalize_text(s.get("candidate_answer")) for s in sub_rows if normalize_text(s.get("candidate_answer"))}
    majority_gold = sum(gold_hits) > len(gold_hits) / 2
    any_not_gold = any(not x for x in gold_hits)
    if main_correct is False and majority_gold:
        return "candidate_majority_subagents_gold_mentioned_main_wrong"
    if main_correct is False and len(candidate_answers) > 1:
        return "candidate_subagents_disagree_main_wrong"
    if main_correct is True and any_not_gold:
        return "candidate_main_correct_despite_unclear_subagent"
    if main_correct is False and any_not_gold:
        return "candidate_possible_wrong_subagent_contamination"
    return ""


def build_aggregation_rows(qid, item_index, question, answer, candidate_item, tag):
    rows = []
    for sub in candidate_item.get("_subagent_rows", []):
        rows.append({
            "item_index": item_index,
            "item_id": item_id(item_index),
            "aggregation_candidate_tag": tag,
            "question": question,
            "answer": answer,
            "question_id": qid,
            "main_prediction": candidate_item.get("prediction", ""),
            "main_is_correct": candidate_item.get("is_correct"),
            "subagent_id": sub.get("subagent_id", ""),
            "subagent_status": sub.get("status", ""),
            "subagent_stop_reason": sub.get("stop_reason", ""),
            "subagent_parse_status": sub.get("parse_status", ""),
            "subagent_error_type": sub.get("error_type", ""),
            "subagent_goal": sub.get("goal", ""),
            "subagent_candidate_answer": sub.get("candidate_answer", ""),
            "subagent_gold_answer_mentioned": sub.get("gold_answer_mentioned", False),
            "subagent_main_prediction_mentioned": sub.get("main_prediction_mentioned", False),
            "subagent_unique_visit_url_count": sub.get("unique_visit_url_count", 0),
            "subagent_new_unique_url_count": sub.get("new_unique_url_count", 0),
            "subagent_budget_credit": sub.get("budget_credit", 0),
            "subagent_budget_credit_reason": sub.get("budget_credit_reason", ""),
            "subagent_reserve_budget_added": sub.get("reserve_budget_added", 0),
            "subagent_reserve_budget_used": sub.get("reserve_budget_used", 0),
            "subagent_budget_decay_reason": sub.get("budget_decay_reason", ""),
            "subagent_budget_decay_applied": sub.get("budget_decay_applied", False),
            "subagent_prune_reason": sub.get("prune_reason", ""),
            "subagent_prune_confidence": sub.get("prune_confidence", 0),
            "subagent_prune_quality": sub.get("prune_quality", "none"),
            "subagent_is_bad_prune": sub.get("is_bad_prune", False),
        })
    return rows


def build_tool_use_summary(runs):
    rows = []
    for name, run in runs.items():
        totals = Counter()
        items = list(run["items"].values())
        for item in items:
            totals["main_search_calls"] += int(item.get("main_search_calls") or 0)
            totals["main_search_query_count"] += int(item.get("main_search_query_count") or 0)
            totals["main_visit_calls"] += int(item.get("main_visit_calls") or 0)
            totals["main_visit_url_count"] += int(item.get("main_visit_url_count") or 0)
            totals["main_python_calls"] += int(item.get("main_python_calls") or 0)
            totals["main_call_sub_agent_calls"] += int(item.get("main_subagent_call_batches") or 0)
            totals["main_subagent_requested_count"] += int(item.get("main_subagent_requested_count") or 0)
            totals["subagent_search_calls"] += int(item.get("subagent_search_calls") or 0)
            totals["subagent_search_query_count"] += int(item.get("subagent_search_query_count") or 0)
            totals["subagent_visit_calls"] += int(item.get("subagent_visit_calls") or 0)
            totals["subagent_visit_url_count"] += int(item.get("subagent_visit_url_count") or 0)
            totals["subagent_python_calls"] += int(item.get("subagent_python_calls") or 0)
        denom = max(len(items), 1)
        for scope in ("main", "subagent"):
            rows.append({
                "run": name,
                "scope": scope,
                "items": len(items),
                "search_calls": totals[f"{scope}_search_calls"],
                "search_query_count": totals[f"{scope}_search_query_count"],
                "visit_calls": totals[f"{scope}_visit_calls"],
                "visit_url_count": totals[f"{scope}_visit_url_count"],
                "python_calls": totals[f"{scope}_python_calls"],
                "call_sub_agent_calls": totals["main_call_sub_agent_calls"] if scope == "main" else 0,
                "subagent_requested_count": totals["main_subagent_requested_count"] if scope == "main" else 0,
                "avg_search_calls": round_float(totals[f"{scope}_search_calls"] / denom),
                "avg_visit_calls": round_float(totals[f"{scope}_visit_calls"] / denom),
                "avg_visit_url_count": round_float(totals[f"{scope}_visit_url_count"] / denom),
            })
    return rows


def build_outcome_summary(aligned_rows):
    counts = Counter(row["outcome"] for row in aligned_rows)
    total = len(aligned_rows)
    return [{
        "outcome": key,
        "count": counts.get(key, 0),
        "rate": round_float(counts.get(key, 0) / total * 100 if total else 0),
    } for key in (
        "both_correct",
        "baseline_correct_candidate_wrong",
        "baseline_wrong_candidate_correct",
        "both_wrong",
        "unscored_or_missing",
    )]


def build_question_type_summary(aligned_rows, redundancy_rows):
    aligned_by_id = {str(r.get("item_index")): r for r in aligned_rows}
    bucket = defaultdict(list)
    for row in redundancy_rows:
        labels = str(row.get("question_type") or "other").split("|")
        for label in labels:
            bucket[label or "other"].append(row)

    rows = []
    for label, items in sorted(bucket.items()):
        with_sub = [r for r in items if int(r.get("subagent_runs") or 0) > 0]
        multi = [r for r in items if int(r.get("subagent_runs") or 0) > 1]
        aligned_subset = [aligned_by_id.get(str(r.get("item_index")), {}) for r in items]
        wrong = sum(1 for r in items if str(r.get("candidate_correct")) == "False")
        rows.append({
            "question_type": label,
            "items": len(items),
            "candidate_wrong_items": wrong,
            "candidate_wrong_rate": round_float(wrong / len(items) * 100 if items else 0),
            "items_with_subagents": len(with_sub),
            "subagent_use_rate": round_float(len(with_sub) / len(items) * 100 if items else 0),
            "multi_subagent_items": len(multi),
            "multi_subagent_rate": round_float(len(multi) / len(items) * 100 if items else 0),
            "avg_subagent_runs": round_float(mean([int(r.get("subagent_runs") or 0) for r in items])),
            "avg_main_subagent_url_jaccard": round_float(mean([float(r.get("main_subagent_url_jaccard") or 0) for r in with_sub])),
            "avg_main_subagent_domain_jaccard": round_float(mean([float(r.get("main_subagent_domain_jaccard") or 0) for r in with_sub])),
            "avg_main_subagent_query_jaccard": round_float(mean([float(r.get("main_subagent_query_jaccard") or 0) for r in with_sub])),
            "avg_main_subagent_query_semantic_similarity": round_float(mean([float(r.get("main_subagent_query_semantic_similarity") or 0) for r in with_sub])),
            "avg_subagent_pairwise_url_jaccard": round_float(mean([float(r.get("subagent_avg_pairwise_url_jaccard") or 0) for r in multi])),
            "avg_subagent_pairwise_domain_jaccard": round_float(mean([float(r.get("subagent_avg_pairwise_domain_jaccard") or 0) for r in multi])),
            "avg_subagent_pairwise_query_jaccard": round_float(mean([float(r.get("subagent_avg_pairwise_query_jaccard") or 0) for r in multi])),
            "avg_subagent_pairwise_query_semantic_similarity": round_float(mean([float(r.get("subagent_avg_pairwise_query_semantic_similarity") or 0) for r in multi])),
            "avg_delta_total_llm_calls": round_float(mean([int(r.get("delta_total_llm_calls") or 0) for r in aligned_subset if r])),
        })
    return rows


def write_judge_input(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def plot_outputs(output_dir, tool_rows, outcome_rows, delegation_rows, redundancy_rows, baseline_name, candidate_name):
    if plt is None:
        return ["matplotlib unavailable; skipped figures"]
    notes = []
    figures = output_dir / "figures"

    # Tool use: compact grouped bars.
    labels = []
    search_vals = []
    visit_vals = []
    subagent_vals = []
    for row in tool_rows:
        labels.append(f"{row['run']}\n{row['scope']}")
        search_vals.append(row["search_query_count"])
        visit_vals.append(row["visit_url_count"])
        subagent_vals.append(row["subagent_requested_count"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(labels))
    ax.bar(x, search_vals, label="search queries", color="#4C78A8")
    ax.bar(x, visit_vals, bottom=search_vals, label="visited urls", color="#F58518")
    bottoms = [a + b for a, b in zip(search_vals, visit_vals)]
    ax.bar(x, subagent_vals, bottom=bottoms, label="subagent requests", color="#54A24B")
    stacked_totals = [a + b + c for a, b, c in zip(search_vals, visit_vals, subagent_vals)]
    if stacked_totals:
        ax.set_ylim(0, max(stacked_totals) * 1.15)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("count")
    ax.set_title("Tool Use by Run and Scope")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "tool_use_counts.png", dpi=180)
    plt.close(fig)

    # Outcome matrix summary.
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [r["outcome"] for r in outcome_rows if r["outcome"] != "unscored_or_missing"]
    values = [r["count"] for r in outcome_rows if r["outcome"] != "unscored_or_missing"]
    ax.barh(labels, values, label="items", color="#4C78A8")
    if values:
        ax.set_xlim(0, max(values) * 1.15)
    ax.set_xlabel("items")
    ax.set_title(f"{baseline_name} vs {candidate_name} Outcomes")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figures / "outcome_counts.png", dpi=180)
    plt.close(fig)

    # Delegation scatter.
    x_vals = [float(r.get("baseline_total_llm_calls") or 0) for r in delegation_rows]
    y_vals = [float(r.get("candidate_subagent_runs") or 0) for r in delegation_rows]
    correct_x = [x for x, r in zip(x_vals, delegation_rows) if r.get("candidate_correct") is True]
    correct_y = [y for y, r in zip(y_vals, delegation_rows) if r.get("candidate_correct") is True]
    wrong_x = [x for x, r in zip(x_vals, delegation_rows) if r.get("candidate_correct") is False]
    wrong_y = [y for y, r in zip(y_vals, delegation_rows) if r.get("candidate_correct") is False]
    other_x = [x for x, r in zip(x_vals, delegation_rows) if r.get("candidate_correct") not in {True, False}]
    other_y = [y for y, r in zip(y_vals, delegation_rows) if r.get("candidate_correct") not in {True, False}]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(correct_x, correct_y, color="#2CA02C", alpha=0.8, label=f"{candidate_name} correct")
    ax.scatter(wrong_x, wrong_y, color="#D62728", alpha=0.8, label=f"{candidate_name} wrong")
    if other_x:
        ax.scatter(other_x, other_y, color="#7F7F7F", alpha=0.8, label="unscored")
    if y_vals:
        ax.set_ylim(-0.2, max(y_vals) + 0.8)
    ax.set_xlabel(f"{baseline_name} total LLM calls")
    ax.set_ylabel(f"{candidate_name} subagent runs")
    ax.set_title("Delegation vs Baseline Difficulty Proxy")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "delegation_scatter.png", dpi=180)
    plt.close(fig)

    # URL overlap histogram.
    vals = [float(r.get("subagent_avg_pairwise_url_jaccard") or 0) for r in redundancy_rows if int(r.get("subagent_runs") or 0) > 1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vals, bins=10, range=(0, 1), label="multi-subagent items", color="#4C78A8")
    ax.set_xlabel("avg pairwise subagent URL Jaccard")
    ax.set_ylabel("items")
    ax.set_title("Subagent URL Overlap")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "url_overlap_hist.png", dpi=180)
    plt.close(fig)
    return notes


def bool_count(rows, key, value=True):
    return sum(1 for r in rows if r.get(key) is value or str(r.get(key)).lower() == str(value).lower())


def write_case_studies(output_dir, aggregation_rows, redundancy_rows, delegation_rows, subagent_detail_rows, aggregation_trace_rows):
    cases_dir = output_dir / "cases"
    top_agg = aggregation_rows[:20]
    agg_lines = ["# Aggregation Candidates", ""]
    if not top_agg:
        agg_lines.append("No aggregation candidates from deterministic heuristics.")
    else:
        trace_by_item = defaultdict(list)
        for event in aggregation_trace_rows:
            trace_by_item[str(event.get("item_index"))].append(event)
        for row in top_agg:
            item_key = str(row["item_index"])
            agg_lines.extend([
                f"## item {row['item_index']} / subagent {row['subagent_id']}",
                f"- tag: {row['aggregation_candidate_tag']}",
                f"- gold: {row['answer']}",
                f"- main_correct: {row['main_is_correct']}",
                f"- subagent_status: {row['subagent_status']}",
                f"- subagent_candidate: {row['subagent_candidate_answer']}",
                f"- goal: {row['subagent_goal']}",
                "",
            ])
            traces = trace_by_item.get(item_key, [])
            if traces:
                agg_lines.append("### main aggregation trace")
                for event in traces:
                    agg_lines.extend([
                        f"- turn {event['turn_index']} [{event['phase']}]",
                        f"  - tools: {event['tool_summary'] or '(none)'}",
                        f"  - excerpt: {event['content_excerpt']}",
                    ])
                agg_lines.append("")
    (cases_dir / "aggregation_candidates.md").write_text("\n".join(agg_lines), encoding="utf-8")

    details_by_item = defaultdict(list)
    for row in subagent_detail_rows:
        details_by_item[str(row.get("item_index"))].append(row)

    top_redundant = sorted(
        redundancy_rows,
        key=lambda r: (float(r.get("subagent_avg_pairwise_url_jaccard") or 0), int(r.get("subagent_runs") or 0)),
        reverse=True,
    )[:20]
    red_lines = ["# Redundancy Candidates", ""]
    for row in top_redundant:
        item_key = str(row["item_index"])
        red_lines.extend([
            f"## item {row['item_index']}",
            f"- subagents: {row['subagent_runs']}",
            f"- avg_pairwise_url_jaccard: {row['subagent_avg_pairwise_url_jaccard']}",
            f"- avg_pairwise_domain_jaccard: {row.get('subagent_avg_pairwise_domain_jaccard', 0)}",
            f"- avg_pairwise_query_jaccard: {row.get('subagent_avg_pairwise_query_jaccard', 0)}",
            f"- avg_pairwise_query_semantic_similarity: {row.get('subagent_avg_pairwise_query_semantic_similarity', 0)}",
            f"- main_subagent_url_jaccard: {row.get('main_subagent_url_jaccard', 0)}",
            f"- main_subagent_query_jaccard: {row.get('main_subagent_query_jaccard', 0)}",
            f"- main_subagent_query_semantic_similarity: {row.get('main_subagent_query_semantic_similarity', 0)}",
            f"- marginal_new_urls: {row['subagent_marginal_new_urls']}",
            f"- question: {row['question']}",
            "",
        ])
        for sub in details_by_item.get(item_key, []):
            red_lines.extend([
                f"### subagent {sub['subagent_id']} - {sub['subagent_status']}",
                f"- goal: {sub['subagent_goal']}",
                f"- queries: {sub['subagent_queries'] or '(none recorded)'}",
                f"- visited_urls: {sub['subagent_visit_urls'] or '(none recorded)'}",
                f"- new_unique_urls: {sub['subagent_new_unique_urls'] or '(none)'}",
                f"- candidate_answer: {sub['subagent_candidate_answer'] or '(not extracted)'}",
                f"- brief_question_jaccard: {sub.get('brief_question_jaccard', 0)}",
                f"- query_question_jaccard: {sub.get('query_question_jaccard', 0)}",
                f"- brief_question_semantic_similarity: {sub.get('brief_question_semantic_similarity', 0)}",
                f"- query_question_semantic_similarity: {sub.get('query_question_semantic_similarity', 0)}",
                f"- llm_calls: {sub['subagent_llm_calls']}",
                f"- max_llm_calls: {sub.get('subagent_max_llm_calls', 0)}",
                f"- budget_credit: {sub.get('subagent_budget_credit', 0)}",
                f"- prune_confidence: {sub.get('subagent_prune_confidence', 0)}",
                f"- prune_reason: {sub.get('subagent_prune_reason', '') or '(none)'}",
                "",
            ])
    (cases_dir / "redundancy_candidates.md").write_text("\n".join(red_lines), encoding="utf-8")

    labelled = [r for r in delegation_rows if r.get("delegation_label")]
    del_lines = ["# Delegation Candidates", ""]
    for row in labelled[:30]:
        del_lines.extend([
            f"## item {row['item_index']}",
            f"- label: {row['delegation_label']}",
            f"- difficulty: {row['difficulty_proxy']}",
            f"- baseline_correct: {row['baseline_correct']}",
            f"- candidate_correct: {row['candidate_correct']}",
            f"- candidate_subagents: {row['candidate_subagent_runs']}",
            f"- question: {row['question']}",
            "",
        ])
    (cases_dir / "delegation_candidates.md").write_text("\n".join(del_lines), encoding="utf-8")


def write_report(output_dir, cfg, aligned_rows, tool_rows, outcome_rows, redundancy_rows, delegation_rows, aggregation_rows, figure_notes):
    total = len(aligned_rows)
    outcome_counts = {r["outcome"]: r["count"] for r in outcome_rows}
    baseline_correct = outcome_counts.get("both_correct", 0) + outcome_counts.get("baseline_correct_candidate_wrong", 0)
    candidate_correct = outcome_counts.get("both_correct", 0) + outcome_counts.get("baseline_wrong_candidate_correct", 0)
    labelled_delegation = Counter(r.get("delegation_label") for r in delegation_rows if r.get("delegation_label"))
    avg_overlap = mean([float(r.get("subagent_avg_pairwise_url_jaccard") or 0) for r in redundancy_rows if int(r.get("subagent_runs") or 0) > 1])
    later_repeat = sum(int(r.get("subagent_later_only_repeat_count") or 0) for r in redundancy_rows)

    lines = [
        f"# {cfg.get('analysis_name', 'analysis')}",
        "",
        "## Headline",
        "",
        f"- Items aligned: {total}",
        f"- Baseline correct: {baseline_correct}/{total} ({round_float(baseline_correct / total * 100 if total else 0)}%)",
        f"- Candidate correct: {candidate_correct}/{total} ({round_float(candidate_correct / total * 100 if total else 0)}%)",
        f"- Candidate gained items: {outcome_counts.get('baseline_wrong_candidate_correct', 0)}",
        f"- Candidate lost items: {outcome_counts.get('baseline_correct_candidate_wrong', 0)}",
        "",
        "## Tool Use",
        "",
    ]
    for row in tool_rows:
        lines.append(
            f"- {row['run']} / {row['scope']}: search_queries={row['search_query_count']}, "
            f"visited_urls={row['visit_url_count']}, subagent_requests={row['subagent_requested_count']}"
        )
    lines.extend([
        "",
        "## Redundant Labor",
        "",
        f"- Mean subagent-subagent URL Jaccard on multi-subagent items: {round_float(avg_overlap)}",
        f"- Later subagents with zero new URLs: {later_repeat}",
        "- See `tables/redundancy_by_item.csv` and `cases/redundancy_candidates.md`.",
        "",
        "## Aggregation Candidates",
        "",
        f"- Deterministic candidate rows: {len(aggregation_rows)}",
        "- These are not final LLM judgements; use `tables/subagent_judge_input.jsonl` for a custom judge.",
        "",
        "## Dynamic Allocation",
        "",
    ])
    if labelled_delegation:
        for label, count in labelled_delegation.most_common():
            lines.append(f"- {label}: {count}")
    else:
        lines.append("- No delegation labels triggered by current thresholds.")
    lines.extend([
        "",
        "## Files",
        "",
        "- Tables: `tables/`",
        "- Figures: `figures/`",
        "- Case candidates: `cases/`",
    ])
    if figure_notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in figure_notes)
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Read-only analysis pipeline for SearchSwarm results.")
    parser.add_argument("--config", required=True, help="YAML or JSON analysis config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline_dir = Path(__file__).resolve().parent
    config_base_dir = Path(cfg["_base_dir"])
    output_dir = resolve_path(pipeline_dir, cfg.get("output_dir", "outputs/default"))
    ensure_dirs(output_dir)
    similarity_meta = setup_similarity_engine(cfg)

    runs = {}
    for run_cfg in cfg.get("runs", []):
        run = load_run(run_cfg, config_base_dir)
        runs[run_cfg["name"]] = run

    comparison = cfg.get("comparison", {})
    baseline_name = comparison.get("baseline") or cfg["runs"][0]["name"]
    candidate_name = comparison.get("candidate") or cfg["runs"][-1]["name"]
    thresholds = cfg.get("thresholds", {})

    aligned_rows, redundancy_rows, delegation_rows, aggregation_rows, aggregation_trace_rows, subagent_detail_rows, judge_input_rows = build_aligned_rows(
        runs,
        baseline_name,
        candidate_name,
        thresholds,
    )
    tool_rows = build_tool_use_summary(runs)
    outcome_rows = build_outcome_summary(aligned_rows)
    question_type_rows = build_question_type_summary(aligned_rows, redundancy_rows)

    tables_dir = output_dir / "tables"
    write_csv(tables_dir / "aligned_items.csv", aligned_rows)
    write_csv(tables_dir / "tool_use_summary.csv", tool_rows)
    write_csv(tables_dir / "method_pair_outcomes.csv", outcome_rows)
    write_csv(tables_dir / "question_type_redundancy_summary.csv", question_type_rows)
    write_csv(tables_dir / "redundancy_by_item.csv", redundancy_rows)
    write_csv(tables_dir / "subagent_redundancy_details.csv", subagent_detail_rows)
    write_csv(tables_dir / "delegation_diagnostics.csv", delegation_rows)
    write_csv(tables_dir / "aggregation_candidates.csv", aggregation_rows)
    write_csv(tables_dir / "aggregation_trace_by_item.csv", aggregation_trace_rows)
    write_judge_input(tables_dir / "subagent_judge_input.jsonl", judge_input_rows)

    figure_notes = plot_outputs(output_dir, tool_rows, outcome_rows, delegation_rows, redundancy_rows, baseline_name, candidate_name)
    write_case_studies(output_dir, aggregation_rows, redundancy_rows, delegation_rows, subagent_detail_rows, aggregation_trace_rows)
    write_report(output_dir, cfg, aligned_rows, tool_rows, outcome_rows, redundancy_rows, delegation_rows, aggregation_rows, figure_notes)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "similarity": similarity_meta,
        "output_dir": str(output_dir),
        "runs": {
            name: {
                "path": run["path"],
                "files": run["files"],
                "items": len(run["items"]),
                "subagent_meta": run["subagent_meta"],
            }
            for name, run in runs.items()
        },
        "tables": sorted(str(p.relative_to(output_dir)) for p in tables_dir.glob("*")),
    }
    write_json(output_dir / "manifest.json", manifest)

    print(f"[analysis] wrote {output_dir}")
    print(f"[analysis] report: {output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
