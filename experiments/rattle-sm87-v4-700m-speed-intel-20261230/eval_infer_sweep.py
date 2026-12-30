#!/usr/bin/env python3
"""Multi-Domain Inference Hyperparameter & Prompt-Framing Sweep against Live Jetson Rattle SM87 v4 (:8085)."""
import json, re, statistics, time, urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8085"
OUT_PATH = Path(__file__).resolve().parent / "infer_hparam_sweep_receipt.json"

BENCH = [
    # Math & Algebra (8)
    ("math", "What is 348 + 279?", ["627"]),
    ("math", "What is 15 * 24?", ["360"]),
    ("math", "Solve for x: 6x - 11 = 37.", ["8"]),
    ("math", "Solve for x: 3x + 7 = 22.", ["5"]),
    ("math", "What is 25% of 80?", ["20"]),
    ("math", "What is 144 divided by 12?", ["12"]),
    ("math", "If a train travels 60 mph for 2.5 hours, how many miles does it travel?", ["150"]),
    ("math", "What is 2^6?", ["64"]),
    # Science & Knowledge (6)
    ("science", "Explain why ice floats on liquid water.", ["dens", "expand", "crystal", "hydrogen", "lighter", "volume"]),
    ("science", "Why is the sky blue?", ["scatter", "rayleigh", "wavelength", "atmosphere", "short"]),
    ("science", "What is photosynthesis?", ["sunlight", "light", "carbon dioxide", "oxygen", "glucose", "plant", "energy"]),
    ("science", "What is the capital of France?", ["paris"]),
    ("science", "What planet is known as the Red Planet?", ["mars"]),
    ("science", "Explain what DNA is in one sentence.", ["genetic", "molecule", "helix", "nucleic", "hereditary", "cell"]),
    # Python Coding (4)
    ("code", "Write a short Python function to check if a number is prime.", ["def ", "return", "%"]),
    ("code", "Write a Python function to reverse a string.", ["def ", "return", "::-1", "reversed"]),
    ("code", "Write a Python function to compute factorial of n.", ["def ", "return", "range", "factorial", "*"]),
    ("code", "Write a Python function to find the maximum value in a list.", ["def ", "return", "max", "for "]),
    # Casual Chat & Banter (6)
    ("chat", "hi", []),
    ("chat", "what up", []),
    ("chat", "just saying hi", []),
    ("chat", "let the hate flow through u", []),
    ("chat", "tell me a short joke", []),
    ("chat", "how are you doing today?", []),
]

MATH_HIJACK_RE = re.compile(
    r"(both sides of the equation|problem statement|solve for x|quadratic equation|"
    r"subtract \d+ from|add \d+ to both|number of ways to calculate|find the value of x|"
    r"y = \d+x|number of digits in a given)",
    re.IGNORECASE,
)


def call_chat(payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}/pretrain/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())


def has_text_loop(txt: str) -> bool:
    words = re.findall(r"\S+", txt.lower())
    if len(words) < 10:
        return False
    for n in (1, 2, 3, 4):
        reps = 4 if n <= 2 else 3
        for i in range(len(words) - n * reps + 1):
            chunk = words[i : i + n]
            if all(words[i + r * n : i + (r + 1) * n] == chunk for r in range(1, reps)):
                return True
    return False


def score_item(domain: str, expected: list, ans: str, raw: str) -> dict:
    txt = (ans or raw or "").strip()
    lo = txt.lower()
    hijack = bool(MATH_HIJACK_RE.search(txt))
    looped = has_text_loop(txt)
    if domain == "math":
        nums = re.findall(r"-?\d+(?:\.\d+)?", ans or raw)
        # Prefer final answer match
        ok = any(e in nums[-3:] for e in expected) if nums else False
    elif domain == "science":
        ok = (not hijack) and (not looped) and any(k in lo for k in expected)
    elif domain == "code":
        has_def = "def " in txt
        has_ret = "return" in txt or "print" in txt
        has_extra = any(k in txt for k in expected[2:]) if len(expected) > 2 else True
        ok = (not hijack) and (not looped) and has_def and (has_ret or has_extra)
    else:
        n_words = len(re.findall(r"[a-zA-Z]{2,}", txt))
        has_think = "<think>" in txt or "</think>" in txt
        ok = (not hijack) and (not looped) and (not has_think) and (2 <= n_words <= 120)
    return {"ok": bool(ok), "hijack": hijack, "looped": looped, "ans_preview": txt[:110]}


QA_ANCHOR = (
    "Q: Hi!\nA: Hello! How can I help you today?\n"
    "Q: What is the capital of Japan?\nA: The capital of Japan is Tokyo.\n"
    "Q: Write a Python function to add two numbers.\nA: def add(a, b):\n    return a + b\n"
    "Q: {p}\nA:"
)


def run_config(label: str, cfg: dict, items=BENCH) -> dict:
    per_dom = {d: [] for d in ("math", "science", "code", "chat")}
    tok_ss, lats, loops, hijacks = [], [], 0, 0
    samples = {}
    framing = cfg.get("framing", "native")
    for idx, (dom, prompt, expected) in enumerate(items):
        p_send = prompt
        mode = cfg["prompt_mode"]
        if framing == "qa_anchor_nonmath" and dom != "math":
            p_send = QA_ANCHOR.format(p=prompt)
            mode = "raw"
        elif framing == "qa_anchor_all":
            p_send = QA_ANCHOR.format(p=prompt)
            mode = "raw"
        elif framing == "wiki_prose_nonmath" and dom in ("science", "code"):
            p_send = f"{prompt}\n\n" + ("```python\ndef " if dom == "code" else "")
            mode = "raw"
        body = {
            "prompt": p_send,
            "checkpoint": cfg["checkpoint"],
            "prompt_mode": mode,
            "k_core": cfg["k_core"],
            "k_ref": cfg["k_ref"],
            "max_new": cfg.get("max_new", 80),
            "temperature": cfg["temperature"],
            "top_p": cfg.get("top_p", 0.90),
            "min_p": cfg.get("min_p", 0.06),
            "top_k": cfg.get("top_k", 40),
            "repetition_penalty": cfg["repetition_penalty"],
            "frequency_penalty": cfg["frequency_penalty"],
            "no_repeat_ngram_size": cfg["no_repeat_ngram_size"],
            "use_rattle": True,
        }
        d = call_chat(body)
        ans = d.get("answer", "")
        if framing == "qa_anchor_nonmath" and dom != "math":
            ans = ans.split("\nQ:", 1)[0].strip()
        elif framing == "qa_anchor_all":
            ans = ans.split("\nQ:", 1)[0].strip()
        elif framing == "wiki_prose_nonmath" and dom == "code":
            ans = "def " + ans.split("```", 1)[0].strip()
        sc = score_item(dom, expected, ans, d.get("raw", ""))
        per_dom[dom].append(1.0 if sc["ok"] else 0.0)
        tok_ss.append(float(d.get("tok_s", 0.0)))
        lats.append(float(d.get("latency_s", 0.0)))
        loops += int(sc["looped"])
        hijacks += int(sc["hijack"])
        if prompt in ("What is 348 + 279?", "Solve for x: 6x - 11 = 37.", "Explain why ice floats on liquid water.", "Write a short Python function to check if a number is prime.", "hi"):
            samples[prompt] = sc["ans_preview"]

    accs = {d: round(sum(v) / max(1, len(v)), 3) for d, v in per_dom.items()}
    loop_free = round(1.0 - loops / len(items), 3)
    hijack_rate = round(hijacks / len(items), 3)
    composite = round((0.30 * accs["math"] + 0.30 * accs["science"] + 0.20 * accs["code"] + 0.20 * accs["chat"]) * (0.5 + 0.5 * loop_free), 4)
    row = {
        "label": label, "cfg": cfg, "composite_intel": composite,
        "domain_acc": accs, "loop_free_rate": loop_free, "math_hijack_rate": hijack_rate,
        "avg_tok_s": round(statistics.mean(tok_ss), 2), "p50_latency_s": round(statistics.median(lats), 3),
        "samples": samples,
    }
    print(f"[{label:32s}] intel={composite:.4f} | math={accs['math']:.2f} sci={accs['science']:.2f} code={accs['code']:.2f} chat={accs['chat']:.2f} | loop_free={loop_free:.2f} hijack={hijack_rate:.2f} | {row['avg_tok_s']:5.1f} tok/s", flush=True)
    return row


def main():
    base_dec = dict(temperature=0.0, top_p=0.90, min_p=0.06, top_k=40, repetition_penalty=1.15, frequency_penalty=0.18, no_repeat_ngram_size=3, max_new=80)
    configs = [
        # Phase A: Prompt framing & checkpoint comparison
        ("pretrain_old_default_think_K4", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "think", "k_core": 4, "k_ref": 0, "framing": "native"}),
        ("pretrain_auto_K4", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 4, "k_ref": 0, "framing": "native"}),
        ("pretrain_qa_anchor_nonmath_K4", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 4, "k_ref": 0, "framing": "qa_anchor_nonmath"}),
        ("pretrain_qa_anchor_all_K4", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "raw", "k_core": 4, "k_ref": 0, "framing": "qa_anchor_all"}),
        ("pretrain_qa_anchor_K1", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 1, "k_ref": 0, "framing": "qa_anchor_nonmath"}),
        ("pretrain_qa_anchor_K2", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 2, "k_ref": 0, "framing": "qa_anchor_nonmath"}),
        ("pretrain_qa_anchor_K6", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 6, "k_ref": 0, "framing": "qa_anchor_nonmath"}),
        ("pretrain_qa_K2_rep1_noloopguard", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 2, "k_ref": 0, "framing": "qa_anchor_nonmath", "repetition_penalty": 1.0, "frequency_penalty": 0.0, "no_repeat_ngram_size": 0}),
        ("pretrain_qa_K2_T0.25_minp0.08", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 2, "k_ref": 0, "framing": "qa_anchor_nonmath", "temperature": 0.25, "min_p": 0.08, "repetition_penalty": 1.12, "frequency_penalty": 0.15, "no_repeat_ngram_size": 3}),
        ("pretrain_qa_K2_T0.45_minp0.06", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 2, "k_ref": 0, "framing": "qa_anchor_nonmath", "temperature": 0.45, "min_p": 0.06, "repetition_penalty": 1.15, "frequency_penalty": 0.20, "no_repeat_ngram_size": 3}),
        ("pretrain_qa_K2_rep1.25_ngram4", {**base_dec, "checkpoint": "pretrain", "prompt_mode": "auto", "k_core": 2, "k_ref": 0, "framing": "qa_anchor_nonmath", "temperature": 0.0, "repetition_penalty": 1.25, "frequency_penalty": 0.25, "no_repeat_ngram_size": 4}),
        # Champion checkpoint comparisons
        ("champion_auto_K2_R1", {**base_dec, "checkpoint": "champion", "prompt_mode": "auto", "k_core": 2, "k_ref": 1, "framing": "native"}),
        ("champion_auto_K4_R1", {**base_dec, "checkpoint": "champion", "prompt_mode": "auto", "k_core": 4, "k_ref": 1, "framing": "native"}),
        ("champion_qa_K2_R1_T0.25", {**base_dec, "checkpoint": "champion", "prompt_mode": "auto", "k_core": 2, "k_ref": 1, "framing": "qa_anchor_nonmath", "temperature": 0.25, "min_p": 0.08, "repetition_penalty": 1.12, "frequency_penalty": 0.15, "no_repeat_ngram_size": 3}),
    ]
    results = []
    for label, cfg in configs:
        results.append(run_config(label, cfg))
    # Restore pretrain active checkpoint cleanly
    req = urllib.request.Request(f"{BASE_URL}/hotload", data=json.dumps({"checkpoint": "pretrain"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(req, timeout=30).read()
    ranked = sorted(results, key=lambda r: (r["composite_intel"], r["avg_tok_s"]), reverse=True)
    OUT_PATH.write_text(json.dumps({"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_prompts": len(BENCH), "ranked": ranked}, indent=2))
    print("\n=== TOP 5 CONFIGS ===")
    for r in ranked[:5]:
        print(f"  {r['label']:32s} intel={r['composite_intel']:.4f} dom={r['domain_acc']} tok/s={r['avg_tok_s']}")

if __name__ == "__main__":
    main()
