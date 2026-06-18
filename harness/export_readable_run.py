import argparse
import json
import re
from collections import Counter
from pathlib import Path


TOOL_NAMES = (
    "search",
    "visit",
    "google_scholar",
    "PythonInterpreter",
    "call_sub_agent",
)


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
                print(f"[export_readable_run] skip invalid JSONL line {path}:{line_no}: {exc}")
    return records


def natural_key(path):
    name = str(path)
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def iteration_name(path):
    stem = Path(path).stem
    if stem.endswith("_scored"):
        stem = stem[: -len("_scored")]
    return stem


def iter_result_files(input_folder):
    folder = Path(input_folder)

    scored_by_iteration = {}
    scored_candidates = list(folder.glob("iter*_scored.jsonl")) + list(folder.glob("iter*/iter*_scored.jsonl"))
    for path in scored_candidates:
        key = iteration_name(path)
        existing = scored_by_iteration.get(key)
        if existing is None or Path(existing).parent == folder:
            scored_by_iteration[key] = path
    scored = sorted(scored_by_iteration.values(), key=natural_key)
    if scored:
        return scored

    files_by_iteration = {}
    candidates = list(folder.glob("iter*.jsonl")) + list(folder.glob("iter*/iter*.jsonl"))
    for path in candidates:
        name = path.name
        if name.endswith("_judge_results.jsonl") or name.endswith("_scored.jsonl"):
            continue
        key = iteration_name(path)
        existing = files_by_iteration.get(key)
        if existing is None or Path(existing).parent == folder:
            files_by_iteration[key] = path
    return sorted(files_by_iteration.values(), key=natural_key)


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


def analyze_messages(messages):
    counts = Counter()
    for msg in messages or []:
        if msg.get("role") != "assistant":
            continue
        counts["llm_calls"] += 1
        for name, args in iter_tool_calls(msg):
            counts["total_tool_calls"] += 1
            counts[f"{name}_calls"] += 1
            if name == "search":
                counts["search_query_count"] += len(extract_arg_values(args, "query", "queries"))
            elif name == "google_scholar":
                counts["scholar_query_count"] += len(extract_arg_values(args, "query", "queries"))
            elif name == "visit":
                counts["visit_url_count"] += len(extract_arg_values(args, "url", "urls"))
            elif name == "call_sub_agent":
                prompts = args.get("prompts") or []
                if isinstance(prompts, list):
                    counts["subagent_requested_count"] += len(prompts)

    for name in TOOL_NAMES:
        counts.setdefault(f"{name}_calls", 0)
    for key in ("llm_calls", "total_tool_calls", "search_query_count", "visit_url_count",
                "scholar_query_count", "subagent_requested_count"):
        counts.setdefault(key, 0)
    return counts


def truncate_text(text, max_chars):
    text = "" if text is None else str(text)
    if max_chars and max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + f"\n\n[truncated: {len(text) - max_chars} chars omitted]"
    return text


def fenced(text, lang="", max_chars=0):
    text = truncate_text(text, max_chars)
    fence = "```"
    if "```" in text:
        fence = "````"
    return f"{fence}{lang}\n{text}\n{fence}"


def json_block(value, max_chars=0):
    return fenced(json.dumps(value, ensure_ascii=False, indent=2), "json", max_chars)


def item_label(item, fallback):
    raw = item.get("item_index", fallback)
    try:
        return f"item_{int(raw):06d}"
    except (TypeError, ValueError):
        return f"item_{fallback:06d}"


def compact_record(item, iter_name, source_file, local_index):
    counts = analyze_messages(item.get("messages") or [])
    return {
        "iteration": iter_name,
        "source_file": str(source_file),
        "local_index": local_index,
        "item_index": item.get("item_index", ""),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "prediction": item.get("prediction", ""),
        "is_correct": item.get("is_correct", ""),
        "judgement": item.get("origin_judgement", ""),
        "termination": item.get("termination", ""),
        "llm_calls": counts["llm_calls"],
        "total_tool_calls": counts["total_tool_calls"],
        "search_calls": counts["search_calls"],
        "search_query_count": counts["search_query_count"],
        "visit_calls": counts["visit_calls"],
        "visit_url_count": counts["visit_url_count"],
        "scholar_calls": counts["google_scholar_calls"],
        "scholar_query_count": counts["scholar_query_count"],
        "python_calls": counts["PythonInterpreter_calls"],
        "subagent_call_batches": counts["call_sub_agent_calls"],
        "subagent_requested_count": counts["subagent_requested_count"],
    }


def write_item_markdown(path, item, iter_name, source_file, local_index, max_chars, include_system):
    counts = analyze_messages(item.get("messages") or [])
    lines = [
        f"# {iter_name} / {item_label(item, local_index)}",
        "",
        "## Metadata",
        "",
        f"- source_file: `{source_file}`",
        f"- local_index: `{local_index}`",
        f"- item_index: `{item.get('item_index', '')}`",
        f"- is_correct: `{item.get('is_correct', '')}`",
        f"- judgement: `{item.get('origin_judgement', '')}`",
        f"- termination: `{item.get('termination', '')}`",
        f"- llm_calls: `{counts['llm_calls']}`",
        f"- total_tool_calls: `{counts['total_tool_calls']}`",
        f"- search_query_count: `{counts['search_query_count']}`",
        f"- visit_url_count: `{counts['visit_url_count']}`",
        "",
        "## Question",
        "",
        truncate_text(item.get("question", ""), max_chars),
        "",
        "## Gold Answer",
        "",
        truncate_text(item.get("answer", ""), max_chars),
        "",
        "## Prediction",
        "",
        truncate_text(item.get("prediction", ""), max_chars),
        "",
    ]

    judge_response = item.get("judge_response") or item.get("judge_raw_response")
    if judge_response:
        lines.extend([
            "## Judge",
            "",
            truncate_text(judge_response, max_chars),
            "",
        ])

    lines.extend(["## Trajectory", ""])
    visible_turn = 0
    for idx, msg in enumerate(item.get("messages") or []):
        role = msg.get("role", "unknown")
        if role == "system" and not include_system:
            continue
        visible_turn += 1
        lines.extend([f"### Turn {visible_turn}: {role}", ""])
        lines.extend(["#### Raw Message JSON", "", json_block(msg, max_chars), ""])

        content = msg.get("content")
        reasoning = msg.get("reasoning_content")
        tool_calls = list(iter_tool_calls(msg))

        if content:
            lines.extend(["#### Content", "", fenced(content, "text", max_chars), ""])
        if reasoning:
            lines.extend(["#### Reasoning Content", "", fenced(reasoning, "text", max_chars), ""])
        if tool_calls:
            lines.extend(["#### Tool Calls", ""])
            for call_idx, (name, args) in enumerate(tool_calls, 1):
                lines.extend([
                    f"##### Tool Call {call_idx}: `{name}`",
                    "",
                    json_block(args, max_chars),
                    "",
                ])

        extra = {
            k: v
            for k, v in msg.items()
            if k not in {"role", "content", "reasoning_content", "tool_calls"}
        }
        if extra:
            lines.extend(["#### Message Metadata", "", json_block(extra, max_chars), ""])

    lines.extend(["## Raw Record JSON", "", json_block(item, max_chars), ""])
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_iteration_outputs(input_path, output_dir, max_chars, include_system):
    iter_name = iteration_name(input_path)
    records = load_jsonl(input_path)
    iter_dir = output_dir / iter_name
    items_dir = iter_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    compact_path = iter_dir / f"{iter_name}_compact.jsonl"
    index_path = iter_dir / "index.md"

    compact_rows = []
    index_lines = [
        f"# {iter_name}",
        "",
        f"- source_file: `{input_path}`",
        f"- items: `{len(records)}`",
        "",
        "| item | correct | termination | llm | tools | search queries | visits | question |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]

    with open(compact_path, "w", encoding="utf-8") as compact_f:
        for local_index, item in enumerate(records):
            compact = compact_record(item, iter_name, input_path, local_index)
            compact_rows.append(compact)
            compact_f.write(json.dumps(compact, ensure_ascii=False) + "\n")

            label = item_label(item, local_index)
            item_path = items_dir / f"{label}.md"
            write_item_markdown(item_path, item, iter_name, input_path, local_index, max_chars, include_system)

            question = str(item.get("question", "")).replace("|", "\\|").replace("\n", " ")
            if len(question) > 120:
                question = question[:117] + "..."
            index_lines.append(
                f"| [{label}](items/{label}.md) | `{compact['is_correct']}` | `{compact['termination']}` "
                f"| {compact['llm_calls']} | {compact['total_tool_calls']} "
                f"| {compact['search_query_count']} | {compact['visit_url_count']} | {question} |"
            )

    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return {
        "iteration": iter_name,
        "source_file": str(input_path),
        "items": len(records),
        "index": str(index_path),
        "compact_jsonl": str(compact_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Export SearchSwarm JSONL trajectories into VSCode-friendly Markdown and compact JSONL."
    )
    parser.add_argument("--input_folder", default=None, help="Result folder containing iter*.jsonl files.")
    parser.add_argument("--input_file", default=None, help="One iter*.jsonl or iter*_scored.jsonl file.")
    parser.add_argument("--output_dir", default=None, help="Output folder. Defaults to <input>/_readable.")
    parser.add_argument("--max_chars", type=int, default=0, help="Max chars per displayed field; 0 keeps full text.")
    parser.add_argument("--include_system", action="store_true", help="Deprecated compatibility flag; system messages are included by default.")
    parser.add_argument("--skip_system", action="store_true", help="Skip system messages in the rendered trajectory view.")
    args = parser.parse_args()

    if not args.input_folder and not args.input_file:
        parser.error("Please provide --input_folder or --input_file.")

    if args.input_file:
        input_paths = [Path(args.input_file)]
        base = input_paths[0].parent
        default_output = base / f"{input_paths[0].stem}_readable"
    else:
        base = Path(args.input_folder)
        input_paths = iter_result_files(base)
        default_output = base / "_readable"

    output_dir = Path(args.output_dir) if args.output_dir else default_output
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        write_iteration_outputs(path, output_dir, args.max_chars, not args.skip_system)
        for path in input_paths
    ]

    top_index = output_dir / "index.md"
    lines = [
        "# Readable Trajectory Export",
        "",
        f"- input: `{base}`",
        f"- iterations: `{len(outputs)}`",
        "",
        "| iteration | items | index | compact jsonl |",
        "|---|---:|---|---|",
    ]
    for item in outputs:
        rel_index = Path(item["index"]).relative_to(output_dir).as_posix()
        rel_compact = Path(item["compact_jsonl"]).relative_to(output_dir).as_posix()
        lines.append(
            f"| {item['iteration']} | {item['items']} | [{rel_index}]({rel_index}) | [{rel_compact}]({rel_compact}) |"
        )
    top_index.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[export_readable_run] wrote {top_index}")


if __name__ == "__main__":
    main()
