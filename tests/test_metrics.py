"""Known-answer tests for src/metrics.py. Run: python3 tests/test_metrics.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import metrics as M


def test_anls():
    assert abs(M.anls_one("1991", ["1990"]) - 0.75) < 1e-9
    assert M.anls_one("hello", ["hello"]) == 1.0
    assert M.anls_one("xyz", ["abcdefgh"]) == 0.0           # NL >= 0.5 -> 0


def test_relaxed():
    assert M.relaxed_correctness("13", "13.5") is True       # within 5%
    assert M.relaxed_correctness("1", "10") is False
    assert M.relaxed_correctness("45%", "0.45") is True
    assert M.relaxed_correctness("cat", "cat") is True
    assert M.relaxed_correctness("cat", "dog") is False


def test_chartqa_norm():
    assert M.chartqa_correct("13.5.", ["13"]) is True        # strips one trailing period


def test_pope_parser():
    assert M.pope_parse("No, there is no truck.") == "no"
    assert M.pope_parse("Yes.") == "yes"
    assert M.pope_parse("There is not a dog") == "no"
    assert M.pope_parse("yes it is present") == "yes"


def test_pope_metrics():
    preds = ["yes", "no", "yes", "no"]
    gts = ["yes", "no", "no", "no"]      # 1 FP, 3 correct
    m = M.pope_metrics(preds, gts)
    assert abs(m["accuracy"] - 75.0) < 1e-9
    assert abs(m["yes_ratio"] - 50.0) < 1e-9


def test_coco_toolkit():
    refs = {0: ["a man is riding a bicycle on the street",
                "a person rides a bike down the road"],
            1: ["a dog is sleeping on a couch", "a dog lies on the sofa"]}
    preds = {0: ["a man is riding a bicycle on the street"],
             1: ["a dog is sleeping on a couch"]}
    # NOTE: METEOR is skipped here ONLY because this project path contains spaces,
    # which breaks Meteor's paraphrase-data file URL (known pycocoevalcap bug).
    # Production scoring keeps METEOR (skip_meteor=False) and errors loudly if broken.
    out = M.coco_caption_scores(refs, preds, skip_meteor=True)
    assert "CIDEr" in out and "Bleu_4" in out and "ROUGE_L" in out
    assert out["Bleu_1"] > 50.0        # near-exact predictions -> high BLEU-1
    print("   COCO toolkit scores (METEOR skipped, path-space bug):",
          {k: round(v, 1) for k, v in out.items()})


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn(); passed += 1
        print(f"[PASS] {fn.__name__}")
    print(f"\n{passed}/{len(fns)} tests passed.")
