"""
Task A.1 — Synthetic Test Set Generation (8 điểm)
Output: testset_v1.csv
"""

import sys, os, json, re, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from openai import OpenAI
from langchain_community.document_loaders import DirectoryLoader, TextLoader

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, GENERATOR_MODEL, DATA_DIR

PHASE_A_DIR = os.path.dirname(os.path.abspath(__file__))
client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)


def call_llm(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=GENERATOR_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def extract_json(text: str) -> dict | None:
    """Robust JSON extraction từ LLM output."""
    # Try 1: parse toàn bộ
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try 2: tìm block {...} kể cả multi-line
    match = re.search(r'\{.*?\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    # Try 3: extract thủ công bằng regex
    q = re.search(r'"question"\s*:\s*"([^"]+)"', text)
    a = re.search(r'"answer"\s*:\s*"([^"]+)"', text)
    if q and a:
        return {"question": q.group(1), "answer": a.group(1)}
    return None


def generate_simple(chunk: str) -> dict | None:
    prompt = f"""Read this text and create ONE factual question with a short answer.

Text: {chunk[:1200]}

Reply with ONLY this JSON (no explanation):
{{"question": "your question here", "answer": "short answer here"}}"""
    try:
        raw = call_llm(prompt)
        data = extract_json(raw)
        if data and "question" in data and "answer" in data:
            return {"question": data["question"], "ground_truth": data["answer"],
                    "contexts": [chunk[:800]], "evolution_type": "simple"}
    except Exception:
        pass
    return None


def generate_reasoning(chunk: str) -> dict | None:
    prompt = f"""Read this text and create ONE reasoning question (why/how/compare/what-if) with answer.

Text: {chunk[:1200]}

Reply with ONLY this JSON (no explanation):
{{"question": "your reasoning question here", "answer": "answer here"}}"""
    try:
        raw = call_llm(prompt)
        data = extract_json(raw)
        if data and "question" in data and "answer" in data:
            return {"question": data["question"], "ground_truth": data["answer"],
                    "contexts": [chunk[:800]], "evolution_type": "reasoning"}
    except Exception:
        pass
    return None


def generate_multi_context(chunk1: str, chunk2: str) -> dict | None:
    prompt = f"""Read these TWO texts and create ONE question that requires BOTH texts to answer.

Text 1: {chunk1[:700]}

Text 2: {chunk2[:700]}

Reply with ONLY this JSON (no explanation):
{{"question": "question needing both texts", "answer": "combined answer"}}"""
    try:
        raw = call_llm(prompt)
        data = extract_json(raw)
        if data and "question" in data and "answer" in data:
            return {"question": data["question"], "ground_truth": data["answer"],
                    "contexts": [chunk1[:700], chunk2[:700]], "evolution_type": "multi_context"}
    except Exception:
        pass
    return None


def main():
    print("Loading documents...")
    loader = DirectoryLoader(DATA_DIR, glob="**/*.md", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    documents = loader.load()
    print(f"  {len(documents)} documents loaded")

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    texts = [c.page_content for c in chunks if len(c.page_content) > 100]
    print(f"  {len(texts)} usable chunks")

    random.seed(42)
    random.shuffle(texts)

    # Repeat chunks nếu không đủ
    while len(texts) < 60:
        texts = texts + texts
    texts = texts[:80]

    results = []

    def collect(etype, target, generator_fn, *extra_args):
        done = sum(1 for r in results if r["evolution_type"] == etype)
        print(f"\nGenerating {etype.upper()} ({target} needed)...")
        i = 0
        fails = 0
        while done < target and i < len(texts) and fails < 30:
            if etype == "multi_context":
                item = generator_fn(texts[i], texts[(i + 1) % len(texts)])
                i += 2
            else:
                item = generator_fn(texts[i])
                i += 1
            if item:
                results.append(item)
                done += 1
                print(f"  [{done}/{target}] {item['question'][:65]}...")
            else:
                fails += 1

    collect("simple",       25, generate_simple)
    collect("reasoning",    13, generate_reasoning)
    collect("multi_context", 12, generate_multi_context)

    df = pd.DataFrame(results)
    out_path = os.path.join(PHASE_A_DIR, "testset_v1.csv")
    df.to_csv(out_path, index=False)

    print(f"\n{'='*45}")
    print("ACCEPTANCE CRITERIA:")
    print(f"  Rows >= 50: {'✓' if len(df) >= 50 else '✗'} ({len(df)} rows)")
    for col in ["question", "ground_truth", "contexts", "evolution_type"]:
        print(f"  Has '{col}': {'✓' if col in df.columns else '✗'}")
    print(f"\nDistribution:\n{df['evolution_type'].value_counts().to_string()}")
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
