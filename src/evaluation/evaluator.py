from pathlib import Path
from typing import Sequence

import src.models.schemas as models
from src.utils.exceptions import EvaluationError


class RecallEvaluator:
    """Compute Character-IoU and Recall@k metrics over search results."""

    def compute_iou(
        self,
        src1: models.MinimalSource,
        src2: models.MinimalSource,
    ) -> float:
        """Compute character-span Intersection-over-Union for two sources.

        Args:
            src1: First source span.
            src2: Second source span.

        Returns:
            Character-span IoU in [0.0, 1.0], or 0.0 for different files.
        """
        if src1.file_path != src2.file_path:
            return 0.0

        s1, e1 = src1.first_character_index, src1.last_character_index
        s2, e2 = src2.first_character_index, src2.last_character_index

        intersection = max(0, min(e1, e2) - max(s1, s2))
        union = max(e1, e2) - min(s1, s2)

        if intersection == 0 or union <= 0:
            return 0.0

        return intersection / union

    def evaluate_query(
        self,
        retrieved: Sequence[models.MinimalSource],
        ground_truth: Sequence[models.MinimalSource],
        k: int,
        iou_threshold: float = 0.05,
    ) -> float:
        """Compute Recall@k for a single question.

        Args:
            retrieved: Ordered retrieved source spans.
            ground_truth: Reference ground-truth source spans.
            k: Cutoff rank k.
            iou_threshold: Minimum Character-IoU required for a match.

        Returns:
            Fraction of ground-truth sources matched within top-k results.
        """
        if not ground_truth:
            return 1.0

        if not retrieved or k <= 0:
            return 0.0

        top_k = retrieved[:min(k, len(retrieved))]

        found = 0
        for gt in ground_truth:
            if any(
                self.compute_iou(gt, src) >= iou_threshold for src in top_k
            ):
                found += 1

        return found / len(ground_truth)

    def evaluate_dataset(
        self,
        student_results_path: Path,
        dataset_path: Path,
    ) -> dict[str, float]:
        """Evaluate dataset-wide Recall@k from saved search results JSON.

        Args:
            student_results_path: Path to StudentSearchResults JSON file.
            dataset_path: Path to AnsweredQuestion dataset JSON file.

        Returns:
            Mapping from "Recall@k" labels to mean recall scores.
        """
        if not student_results_path or not dataset_path:
            return {}

        try:
            student_results = models.StudentSearchResults.model_validate_json(
                student_results_path.read_text(encoding='utf-8')
            )
            dataset = models.RagDataset.model_validate_json(
                dataset_path.read_text(encoding='utf-8')
            )
        except (OSError, ValueError) as exc:
            raise EvaluationError(
                f"Failed to load evaluation data: {exc}"
            ) from exc

        student_results_map = {
            minimal_search.question_id: minimal_search.retrieved_sources
            for minimal_search in student_results.search_results
        }

        dataset_map = {
            answered.question_id: answered.sources
            for answered in dataset.rag_questions
            if isinstance(answered, models.AnsweredQuestion)
        }

        if not dataset_map or not student_results_map:
            return {}

        recalls = {k: 0.0 for k in (1, 3, 5, 10) if k <= student_results.k}
        if not recalls:
            return {}

        for qid, retrieved in student_results_map.items():
            if qid in dataset_map:
                for k in recalls:
                    recalls[k] += self.evaluate_query(
                        retrieved,
                        dataset_map[qid],
                        k,
                    )

        count = len(dataset_map)
        final_recalls = dict()

        for k, value in recalls.items():
            final_recalls[f"Recall@{k}"] = value / count

        return final_recalls
