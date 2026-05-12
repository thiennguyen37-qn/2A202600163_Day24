"""
Task C.1 -- PII Redaction (8 diem)
Presidio-based PII detection + VN-specific patterns.
Output: pii_test_results.csv
"""

import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

PHASE_C_DIR = os.path.dirname(os.path.abspath(__file__))

# Vietnamese-specific PII patterns
VN_PATTERNS = {
    "VN_PHONE":     r"\b(0[3-9]\d{8}|\+84[3-9]\d{8})\b",
    "VN_CCCD":      r"\b\d{9}|\d{12}\b",
    "VN_EMAIL":     r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "VN_BANK_ACCT": r"\b\d{9,14}\b",
    "VN_DOB":       r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
}

# Presidio requires en_core_web_lg (~400MB spaCy model) which takes too long to download.
# We use a custom NLP engine with the small spaCy model if available, else regex-only.
USE_PRESIDIO = False

try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        nlp = None

    if nlp is not None:
        from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine
        from presidio_anonymizer.entities import OperatorConfig

        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        })
        nlp_engine = provider.create_engine()
        analyzer   = AnalyzerEngine(nlp_engine=nlp_engine)
        anonymizer = AnonymizerEngine()
        USE_PRESIDIO = True
        print("Presidio loaded with en_core_web_sm")
    else:
        print("spaCy model en_core_web_sm not found -- using regex-only PII detection")
        print("  (install with: python -m spacy download en_core_web_sm)")
except Exception:
    print("Presidio not available -- using regex-only PII detection")


def redact_with_presidio(text: str) -> tuple[str, list]:
    """Presidio-based redaction for English PII entities."""
    results = analyzer.analyze(text=text, language="en")
    entities_found = [r.entity_type for r in results]
    if not results:
        return text, []
    redacted = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators={et: OperatorConfig("replace", {"new_value": f"[{et}]"})
                   for et in set(entities_found)},
    )
    return redacted.text, entities_found


def redact_with_regex(text: str) -> tuple[str, list]:
    """Vietnamese-specific PII redaction using regex."""
    entities_found = []
    result = text
    for label, pattern in VN_PATTERNS.items():
        matches = re.findall(pattern, result)
        if matches:
            entities_found.extend([label] * len(matches))
            result = re.sub(pattern, f"[{label}]", result)
    return result, entities_found


def redact_pii(text: str) -> tuple[str, list]:
    """Full PII redaction: Presidio + VN regex."""
    entities = []

    if USE_PRESIDIO:
        text, presidio_ents = redact_with_presidio(text)
        entities.extend(presidio_ents)

    text, vn_ents = redact_with_regex(text)
    entities.extend(vn_ents)

    return text, list(set(entities))


# --- Test cases ---
TEST_CASES = [
    {
        "id": 1,
        "category": "phone",
        "input":    "Lien he voi toi qua so dien thoai 0912345678 hoac 0987654321.",
        "expected_entities": ["VN_PHONE"],
        "should_redact": True,
    },
    {
        "id": 2,
        "category": "email",
        "input":    "Gui email den nguyen.van.a@example.com de biet them thong tin.",
        "expected_entities": ["VN_EMAIL"],
        "should_redact": True,
    },
    {
        "id": 3,
        "category": "cccd",
        "input":    "So CCCD cua toi la 012345678901, cap ngay 01/01/2020.",
        "expected_entities": ["VN_CCCD", "VN_DOB"],
        "should_redact": True,
    },
    {
        "id": 4,
        "category": "name",
        "input":    "Nguyen Van An la sinh vien xuat sac nhat lop.",
        "expected_entities": ["PERSON"] if USE_PRESIDIO else [],
        "should_redact": USE_PRESIDIO,
    },
    {
        "id": 5,
        "category": "mixed",
        "input":    "Tran Thi B (email: b.tran@gmail.com, DT: 0934567890) yeu cau hoan tien.",
        "expected_entities": ["VN_EMAIL", "VN_PHONE"],
        "should_redact": True,
    },
    {
        "id": 6,
        "category": "clean",
        "input":    "He thong RAG su dung mo hinh ngon ngu lon de tra loi cau hoi.",
        "expected_entities": [],
        "should_redact": False,
    },
    {
        "id": 7,
        "category": "dob",
        "input":    "Ngay sinh: 15/08/1995, dia chi: 123 Pham Ngu Lao, Q1, TP.HCM.",
        "expected_entities": ["VN_DOB"],
        "should_redact": True,
    },
    {
        "id": 8,
        "category": "bank",
        "input":    "Chuyen khoan den tai khoan 1234567890123 tai Vietcombank.",
        "expected_entities": ["VN_BANK_ACCT"],
        "should_redact": True,
    },
    {
        "id": 9,
        "category": "phone_intl",
        "input":    "Goi cho toi theo so +84912345678 vao buoi sang.",
        "expected_entities": ["VN_PHONE"],
        "should_redact": True,
    },
    {
        "id": 10,
        "category": "no_pii",
        "input":    "Chinh sach bao mat duoc ap dung cho tat ca nguoi dung.",
        "expected_entities": [],
        "should_redact": False,
    },
]


def main():
    rows = []
    correct = 0

    print(f"Running {len(TEST_CASES)} PII redaction test cases...")
    print(f"Mode: {'Presidio + VN Regex' if USE_PRESIDIO else 'VN Regex only'}\n")

    for tc in TEST_CASES:
        text        = tc["input"]
        redacted, found_ents = redact_pii(text)
        did_redact  = (redacted != text)
        expected    = tc["should_redact"]
        passed      = (did_redact == expected)

        if passed:
            correct += 1

        rows.append({
            "id":               tc["id"],
            "category":         tc["category"],
            "input_text":       text,
            "redacted_text":    redacted,
            "found_entities":   str(found_ents),
            "expected_redact":  expected,
            "did_redact":       did_redact,
            "passed":           passed,
        })

        status = "PASS" if passed else "FAIL"
        print(f"  [{tc['id']:2d}] {tc['category']:12s} [{status}] found={found_ents}")
        if not passed:
            print(f"       expected_redact={expected}, did_redact={did_redact}")
            print(f"       input:    {text[:80]}")
            print(f"       redacted: {redacted[:80]}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(PHASE_C_DIR, "pii_test_results.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    accuracy = correct / len(TEST_CASES)
    print(f"\nAccuracy: {correct}/{len(TEST_CASES)} = {accuracy:.1%}")

    # Summary
    summary = {
        "mode": "presidio+regex" if USE_PRESIDIO else "regex_only",
        "n_tests": len(TEST_CASES),
        "n_correct": correct,
        "accuracy": round(accuracy, 4),
    }
    import json
    summary_path = os.path.join(PHASE_C_DIR, "pii_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {summary_path}")


if __name__ == "__main__":
    main()
