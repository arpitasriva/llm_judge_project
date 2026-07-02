"""
Evaluation harness.

Computes:
  Retrieval: Recall@k, MRR, nDCG@k, context precision
  Answer:    faithfulness + relevance (LLM-as-judge), EM/F1 if gold answers exist
  Cost/latency: p50/p95 retrieval latency, token usage -> $ estimate

Usage:
    python eval/run_eval.py --questions eval/questions.json --top-k 5 --out eval/results.json

"relevant_sources" in questions.json defines which source files count as
"relevant" for a question -- this is the ground truth used for Recall/MRR/nDCG.
A chunk is scored as relevant if its metadata "source" matches one of these.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from store import query as vector_query
from generate import answer_question
from openai import OpenAI

_client = OpenAI()
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gpt-4o-mini")

# ---------- Retrieval metrics ----------

def recall_at_k(hits, relevant_sources):
    retrieved_sources = {h["metadata"].get("source") for h in hits}
    if not relevant_sources:
        return None
    hit_count = len(retrieved_sources & set(relevant_sources))
    return 1.0 if hit_count > 0 else 0.0  # hit-rate style recall for doc-level relevance


def reciprocal_rank(hits, relevant_sources):
    for rank, h in enumerate(hits, start=1):
        if h["metadata"].get("source") in relevant_sources:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits, relevant_sources, k):
    def dcg(rels):
        return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels))

    rels = [1 if h["metadata"].get("source") in relevant_sources else 0 for h in hits[:k]]
    ideal_rels = sorted(rels, reverse=True)
    ideal = dcg(ideal_rels)
    if ideal == 0:
        return 0.0
    return dcg(rels) / ideal


def context_precision(hits, relevant_sources):
    if not hits:
        return 0.0
    relevant_count = sum(1 for h in hits if h["metadata"].get("source") in relevant_sources)
    return relevant_count / len(hits)


# ---------- Answer metrics ----------

def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def exact_match(pred, gold):
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def f1_score(pred, gold):
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    gold_counts = {}
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1
    for t, c in gold_counts.items():
        overlap += min(c, common.get(t, 0))
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


JUDGE_PROMPT = """You are evaluating an AI-generated answer for faithfulness and relevance.

Question: {question}
Context provided to the AI: {context}
AI's answer: {answer}

Score two things from 1-5 (5 = best):
1. faithfulness: is every claim in the answer actually supported by the context? (no hallucination)
2. relevance: does the answer actually address the question asked?

Respond ONLY with JSON: {{"faithfulness": <int>, "relevance": <int>, "rationale": "<one sentence>"}}
"""


def llm_judge_answer(question, context_block, answer):
    prompt = JUDGE_PROMPT.format(question=question, context=context_block[:4000], answer=answer)
    resp = _client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = resp.choices[0].message.content
    try:
        parsed = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group())
    except Exception:
        parsed = {"faithfulness": None, "relevance": None, "rationale": f"PARSE_FAILED: {raw[:200]}"}
    return parsed


# ---------- Main eval loop ----------

def run_eval(questions_path, top_k, out_path):
    with open(questions_path) as f:
        questions = json.load(f)

    per_question_results = []
    retrieval_latencies = []

    for q in questions:
        question = q["question"]
        relevant_sources = set(q.get("relevant_sources", []))
        gold = q.get("gold_answer")

        t0 = time.time()
        hits = vector_query(question, top_k=top_k)
        retrieval_ms = (time.time() - t0) * 1000
        retrieval_latencies.append(retrieval_ms)

        gen_result = answer_question(question, hits)
        context_block = "\n\n".join(h["text"] for h in hits)

        judge = llm_judge_answer(question, context_block, gen_result["answer"])

        row = {
            "question": question,
            "recall_at_k": recall_at_k(hits, relevant_sources),
            "mrr": reciprocal_rank(hits, relevant_sources),
            "ndcg_at_k": ndcg_at_k(hits, relevant_sources, top_k),
            "context_precision": context_precision(hits, relevant_sources),
            "faithfulness": judge.get("faithfulness"),
            "relevance": judge.get("relevance"),
            "judge_rationale": judge.get("rationale"),
            "retrieval_latency_ms": retrieval_ms,
            "answer": gen_result["answer"],
            "no_context": gen_result["no_context"],
            "tokens": gen_result.get("usage"),
        }
        if gold:
            row["exact_match"] = exact_match(gen_result["answer"], gold)
            row["f1"] = f1_score(gen_result["answer"], gold)

        per_question_results.append(row)
        print(f"Q: {question[:60]}... recall={row['recall_at_k']} faithfulness={row['faithfulness']}")

    def avg(key):
        vals = [r[key] for r in per_question_results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    summary = {
        "num_questions": len(questions),
        "top_k": top_k,
        "recall_at_k": avg("recall_at_k"),
        "mrr": avg("mrr"),
        "ndcg_at_k": avg("ndcg_at_k"),
        "context_precision": avg("context_precision"),
        "faithfulness_avg": avg("faithfulness"),
        "relevance_avg": avg("relevance"),
        "exact_match_avg": avg("exact_match"),
        "f1_avg": avg("f1"),
        "retrieval_latency_p50_ms": statistics.median(retrieval_latencies) if retrieval_latencies else None,
        "retrieval_latency_p95_ms": (
            statistics.quantiles(retrieval_latencies, n=20)[18] if len(retrieval_latencies) >= 20
            else max(retrieval_latencies) if retrieval_latencies else None
        ),
    }

    output = {"summary": summary, "per_question": per_question_results}
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()
    run_eval(args.questions, args.top_k, args.out)
