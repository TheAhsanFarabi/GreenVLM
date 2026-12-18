"""
GreenVLM: official benchmark metrics.

- DocVQA : ANLS (Biten et al. 2019)
- ChartQA: relaxed accuracy (Masry et al. 2022 / Pix2Struct / MatCha)
- POPE   : official POPE-repo answer parser + Accuracy/Precision/Recall/F1/Yes-ratio
- COCO   : official COCO caption toolkit via pycocoevalcap (BLEU1-4, METEOR, ROUGE-L, CIDEr)

Each metric is implemented to match the original benchmark definition exactly.
"""
import os
import re
import shutil
from typing import List, Dict

# Meteor resolves its paraphrase data from the jar's OWN location, which breaks when
# the project path contains spaces (URL double-encoding bug). Fix: run Meteor from a
# space-free copy of its jar + data under ~/.cache/greenvlm/meteor/.
_METEOR_CACHE = os.path.expanduser("~/.cache/greenvlm/meteor")


def _ensure_meteor_nospace():
    import pycocoevalcap
    src = os.path.join(list(pycocoevalcap.__path__)[0], "meteor")
    jar_dst = os.path.join(_METEOR_CACHE, "meteor-1.5.jar")
    data_dst = os.path.join(_METEOR_CACHE, "data")
    os.makedirs(_METEOR_CACHE, exist_ok=True)
    if not os.path.exists(jar_dst):
        shutil.copy2(os.path.join(src, "meteor-1.5.jar"), jar_dst)
    if not os.path.isdir(data_dst):
        shutil.copytree(os.path.join(src, "data"), data_dst)
    from pycocoevalcap.meteor import meteor as _mt
    _mt.METEOR_JAR = jar_dst          # absolute, space-free -> data URL resolves correctly
    return _mt.Meteor


# ----------------------------------------------------------------------------
# (a) DocVQA — ANLS
# ----------------------------------------------------------------------------
def _norm_ws(s: str) -> str:
    return " ".join(str(s).lower().strip().split())


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls_one(pred: str, ground_truths: List[str], threshold: float = 0.5) -> float:
    """Per-question ANLS as implemented in lmms-eval / VLMEvalKit:
    similarity = 1 - min(normalized Levenshtein distance over answers); the score is
    set to 0 only when similarity < threshold (so an exact 0.5 is KEPT)."""
    p = _norm_ws(pred)
    vals = []
    for gt in ground_truths:
        g = _norm_ws(gt)
        L = max(len(p), len(g))
        vals.append(0.0 if L == 0 else _levenshtein(p, g) / L)
    if not vals:
        return 0.0
    s = 1.0 - min(vals)
    return 0.0 if s < threshold else s


def anls_score(preds: List[str], gts: List[List[str]]) -> float:
    """Mean ANLS x 100 over all questions."""
    if not preds:
        return 0.0
    return 100.0 * sum(anls_one(p, g) for p, g in zip(preds, gts)) / len(preds)


# ----------------------------------------------------------------------------
# (b) ChartQA — relaxed accuracy
# ----------------------------------------------------------------------------
def _to_float(t: str):
    try:
        return float(t.rstrip("%")) / 100.0 if t.endswith("%") else float(t)
    except ValueError:
        return None


def relaxed_correctness(target: str, prediction: str, max_relative_change: float = 0.05) -> bool:
    p, t = _to_float(prediction), _to_float(target)
    if p is not None and t:                     # numeric comparison (t != 0)
        return abs(p - t) / abs(t) <= max_relative_change
    return prediction.lower() == target.lower()


def _chartqa_norm(pred: str) -> str:
    """Only normalization allowed on the prediction: strip whitespace and ONE
    trailing period."""
    p = str(pred).strip()
    if p.endswith("."):
        p = p[:-1]
    return p


def chartqa_correct(pred: str, ground_truths: List[str]) -> bool:
    p = _chartqa_norm(pred)
    return any(relaxed_correctness(str(gt), p) for gt in ground_truths)


def chartqa_robust(pred, gts) -> float:
    """Robust ChartQA relaxed match (as in src/final_analysis_v4.py): tolerates
    markdown/leading-phrase wrappers by extracting the first number for numeric targets
    and the leading clause for textual targets."""
    p = str(pred or "").replace("**", "").strip().rstrip(".")
    for g in gts:
        g = str(g).strip()
        try:
            float(g)
            numeric = True
        except ValueError:
            numeric = False
        if numeric:
            nums = re.findall(r"[-+]?\d*\.?\d+", p.replace(",", ""))
            if nums and relaxed_correctness(g, nums[0]):
                return 1.0
        else:
            lead = re.split(r"\s*[,(;:]|\s+-\s+", p)[0].strip(" .").lower()
            if p.lower() == g.lower() or lead == g.lower():
                return 1.0
    return 0.0


def chartqa_scores(items: List[Dict]) -> Dict[str, float]:
    """items: dicts with keys prediction, ground_truth, chartqa_type ('human'|'augmented').
    Returns human, augmented, and avg = mean(human, augmented), each x100."""
    buckets = {"human": [], "augmented": []}
    for it in items:
        typ = it.get("chartqa_type", "human")
        buckets.setdefault(typ, []).append(
            chartqa_correct(it.get("prediction", ""), it.get("ground_truth") or []))
    out = {}
    for k in ("human", "augmented"):
        out[k] = 100.0 * sum(buckets[k]) / len(buckets[k]) if buckets[k] else 0.0
    out["avg"] = (out["human"] + out["augmented"]) / 2.0
    return out


# ----------------------------------------------------------------------------
# (c) POPE — official parser + metrics
# ----------------------------------------------------------------------------
def pope_parse(answer: str) -> str:
    """Exact parser from the POPE repo."""
    text = answer
    if "." in text:
        text = text.split(".")[0]
    text = text.replace(",", "")
    words = text.split(" ")
    if "No" in words or "not" in words or "no" in words:
        return "no"
    return "yes"


def pope_metrics(preds: List[str], gts: List[str]) -> Dict[str, float]:
    """preds/gts are parsed labels 'yes'/'no'. Positive class = 'yes'."""
    tp = sum(1 for p, g in zip(preds, gts) if p == "yes" and g == "yes")
    fp = sum(1 for p, g in zip(preds, gts) if p == "yes" and g == "no")
    fn = sum(1 for p, g in zip(preds, gts) if p == "no" and g == "yes")
    tn = sum(1 for p, g in zip(preds, gts) if p == "no" and g == "no")
    n = len(preds)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": 100.0 * (tp + tn) / n if n else 0.0,
        "precision": 100.0 * prec, "recall": 100.0 * rec, "f1": 100.0 * f1,
        "yes_ratio": 100.0 * sum(1 for p in preds if p == "yes") / n if n else 0.0,
    }


def pope_report(splits: Dict[str, List[Dict]]) -> Dict[str, Dict[str, float]]:
    """splits: {split_name: [ {prediction, ground_truth(list)} ... ]}.
    Returns per-split metrics plus an 'avg' over the splits."""
    out = {}
    for name, items in splits.items():
        preds = [pope_parse(it.get("prediction", "")) for it in items]
        gts = [str((it.get("ground_truth") or ["no"])[0]).strip().lower() for it in items]
        out[name] = pope_metrics(preds, gts)
    if out:
        keys = next(iter(out.values())).keys()
        out["avg"] = {k: sum(out[s][k] for s in out) / len(out) for k in keys}
    return out


# ----------------------------------------------------------------------------
# (d) COCO — official pycocoevalcap toolkit
# ----------------------------------------------------------------------------
def coco_caption_scores(references: Dict, predictions: Dict, skip_meteor: bool = False) -> Dict[str, float]:
    """references: {image_id: [ref, ...]}, predictions: {image_id: [one_caption]}.
    Corpus-level BLEU-1..4, METEOR, ROUGE-L, CIDEr via the official toolkit.
    Requires Java (PTB tokenizer + METEOR). SPICE is intentionally skipped.

    skip_meteor is False by default: production scoring includes METEOR and will
    raise loudly if it fails (no silent fallback). It exists only so unit tests and
    environments with the known 'space in path' Meteor bug can be run deliberately."""
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider

    gts = {k: [{"caption": str(c)} for c in v] for k, v in references.items()}
    res = {k: [{"caption": str(v[0] if isinstance(v, list) else v)}] for k, v in predictions.items()}

    tok = PTBTokenizer()
    gts, res = tok.tokenize(gts), tok.tokenize(res)

    scorers = [(Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"])]
    if not skip_meteor:
        Meteor = _ensure_meteor_nospace()      # space-free jar so Meteor finds its data
        scorers.append((Meteor(), "METEOR"))
    scorers += [(Rouge(), "ROUGE_L"), (Cider(), "CIDEr")]
    out = {}
    for scorer, name in scorers:
        score, _ = scorer.compute_score(gts, res)
        if isinstance(name, list):
            for n, s in zip(name, score):
                out[n] = float(s) * 100.0
        else:
            out[name] = float(score) * 100.0
    return out
