import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from evals.eval_utils import (
    DATASET_PATH,
    PIPELINE_RESULTS_PATH,
    dataset_by_qid,
    load_dataset,
    load_results,
)

RESULTS_PATH = PIPELINE_RESULTS_PATH


# ---------------------------------------------------------------------------
# Các hàm metric
# ---------------------------------------------------------------------------

def _topk_qids(candidates_list, k):
    """Gộp Q-ID của top-k candidate từ mọi mention được trích xuất."""
    qids = set()
    for ent_cand in candidates_list:
        for c in ent_cand.get("candidates", [])[:k]:
            if c.get("id"):
                qids.add(c["id"])
    return qids


def recall_at_k(gold_qids, candidates_list, k):
    """
    Recall@K (cấp entity): tỷ lệ gold entity xuất hiện trong top-k candidates
    của bất kỳ mention nào. Trả về None nếu câu không có gold.
    """
    if not gold_qids:
        return None
    return len(gold_qids & _topk_qids(candidates_list, k)) / len(gold_qids)


def hit_at_k(gold_qids, candidates_list, k):
    """
    Hit@K (cấp câu hỏi): 1.0 nếu có ÍT NHẤT MỘT gold entity trong top-k
    candidates, ngược lại 0.0. Trả về None nếu câu không có gold.
    """
    if not gold_qids:
        return None
    return 1.0 if (gold_qids & _topk_qids(candidates_list, k)) else 0.0


def macro_recall_at_k(gold_sets, candidates_lists, k):
    """
    MACRO Recall@K: R@K của từng CÂU HỎI rồi lấy trung bình cộng.
    Mỗi câu hỏi là 1 phiếu bầu, bất kể câu đó có bao nhiêu gold entity.
    """
    scores = [recall_at_k(g, c, k) for g, c in zip(gold_sets, candidates_lists)]
    scores = [s for s in scores if s is not None]
    return sum(scores) / len(scores) if scores else 0.0


def micro_recall_at_k(gold_sets, candidates_lists, k):
    """
    MICRO Recall@K: tổng số gold entity tìm được / tổng số gold entity toàn tập.
    Mỗi ENTITY là 1 phiếu bầu, câu nhiều gold có trọng số lớn hơn.
    """
    found = 0.0
    total = 0
    for gold, cands in zip(gold_sets, candidates_lists):
        r = recall_at_k(gold, cands, k)
        if r is not None:
            found += r * len(gold)  # r = found / len(gold) => khôi phục số gold tìm được
            total += len(gold)
    return found / total if total else 0.0


def hit_rate_at_k(gold_sets, candidates_lists, k):
    """Tỷ lệ câu hỏi có ≥1 gold entity trong top-k candidates."""
    hits = [hit_at_k(g, c, k) for g, c in zip(gold_sets, candidates_lists)]
    hits = [h for h in hits if h is not None]
    return sum(hits) / len(hits) if hits else 0.0


def fully_covered_count(gold_sets, candidates_lists, k):
    """Số câu hỏi mà TOÀN BỘ gold entity đều nằm trong top-k candidates."""
    return sum(
        1
        for g, c in zip(gold_sets, candidates_lists)
        if recall_at_k(g, c, k) == 1.0
    )


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------

def main():
    dataset_by_idx = dataset_by_qid(load_dataset(DATASET_PATH))
    results = load_results(RESULTS_PATH)

    total_tp = total_pred = total_gold = total_mentions = 0
    macro_p_sum = macro_r_sum = macro_f1_sum = 0.0
    all_gold = []   # gold sets toàn tập
    all_cands = []  # candidates toàn tập

    for qid, res in results.items():
        gold_qids = set(dataset_by_idx.get(qid, {}).get("topic_entity", {}).keys())
        candidates_list = res.get("entities linking candidates", [])

        # Top-1 của mỗi mention = dự đoán chốt (giữ trùng lặp để đếm FP đúng)
        predicted = [
            ec["candidates"][0]["id"]
            for ec in candidates_list
            if ec.get("candidates") and ec["candidates"][0].get("id")
        ]

        # Mỗi gold QID chỉ được khớp TP một lần; dự đoán còn lại là FP
        tp = len(gold_qids & set(predicted))

        total_tp += tp
        total_pred += len(predicted)
        total_gold += len(gold_qids)
        total_mentions += len(candidates_list)

        prec = tp / len(predicted) if predicted else 0.0
        rec = tp / len(gold_qids) if gold_qids else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        macro_p_sum += prec
        macro_r_sum += rec
        macro_f1_sum += f1
        all_gold.append(gold_qids)
        all_cands.append(candidates_list)

    n = len(results)
    n_gold_q = sum(1 for g in all_gold if g)  # số câu có gold

    # Micro P/R/F1 (gộp toàn tập)
    micro_p = total_tp / total_pred if total_pred else 0.0
    micro_r = total_tp / total_gold if total_gold else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r > 0 else 0.0

    # Macro P/R/F1 (trung bình theo từng câu)
    macro_p = macro_p_sum / n
    macro_r = macro_r_sum / n
    macro_f1 = macro_f1_sum / n

    # Recall@K — macro (mỗi câu 1 phiếu) vs micro (mỗi entity 1 phiếu)
    macro_r1 = macro_recall_at_k(all_gold, all_cands, 1)
    macro_r3 = macro_recall_at_k(all_gold, all_cands, 3)
    macro_r5 = macro_recall_at_k(all_gold, all_cands, 5)
    micro_r1 = micro_recall_at_k(all_gold, all_cands, 1)
    micro_r3 = micro_recall_at_k(all_gold, all_cands, 3)
    micro_r5 = micro_recall_at_k(all_gold, all_cands, 5)

    # Hit-rate và fully-covered theo câu
    hit_rate_1 = hit_rate_at_k(all_gold, all_cands, 1)
    hit_rate_3 = hit_rate_at_k(all_gold, all_cands, 3)
    hit_rate_5 = hit_rate_at_k(all_gold, all_cands, 5)
    n_full1 = fully_covered_count(all_gold, all_cands, 1)
    n_full3 = fully_covered_count(all_gold, all_cands, 3)
    n_full5 = fully_covered_count(all_gold, all_cands, 5)

    # -----------------------------------------------------------------------
    # In kết quả
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("ENTITY LINKING EVALUATION")
    print("=" * 60)
    print(f"Total questions evaluated: {n}")
    print(f"Total gold entities: {total_gold}")
    print(f"Total mentions extracted by NER: {total_mentions}")
    print(f"Total predicted entities: {total_pred}")
    print(f"Total true positives: {total_tp}")
    print()
    print("Hit rate per question (>=1 gold entity found):")
    print(f"  in top-1: {hit_rate_1:.4f}  ({round(hit_rate_1 * n_gold_q)}/{n_gold_q} questions)")
    print(f"  in top-3: {hit_rate_3:.4f}  ({round(hit_rate_3 * n_gold_q)}/{n_gold_q} questions)")
    print(f"  in top-5: {hit_rate_5:.4f}  ({round(hit_rate_5 * n_gold_q)}/{n_gold_q} questions)")
    print()
    print("Micro-average:")
    print(f"  Precision: {micro_p:.4f}")
    print(f"  Recall:    {micro_r:.4f}")
    print(f"  F1:        {micro_f1:.4f}")
    print()
    print("Macro-average:")
    print(f"  Precision: {macro_p:.4f}")
    print(f"  Recall:    {macro_r:.4f}")
    print(f"  F1:        {macro_f1:.4f}")
    print()
    print(f"Recall@K (gold entities in top-K candidates, {n_gold_q}/{n} questions with gold):")
    print(f"  Macro R@1: {macro_r1:.4f}  ({n_full1}/{n_gold_q} questions fully covered)")
    print(f"  Macro R@3: {macro_r3:.4f}  ({n_full3}/{n_gold_q} questions fully covered)")
    print(f"  Macro R@5: {macro_r5:.4f}  ({n_full5}/{n_gold_q} questions fully covered)")
    print(f"  Micro R@1: {micro_r1:.4f}  ({round(micro_r1 * total_gold)}/{total_gold} gold entities)")
    print(f"  Micro R@3: {micro_r3:.4f}  ({round(micro_r3 * total_gold)}/{total_gold} gold entities)")
    print(f"  Micro R@5: {micro_r5:.4f}  ({round(micro_r5 * total_gold)}/{total_gold} gold entities)")
    print("=" * 60)

if __name__ == "__main__":
    main()
