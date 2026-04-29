from collections import Counter
from typing import Dict, List, Optional


class QuizAnalyzer:
    """Analyzes quiz answers and identifies weak topics."""

    def __init__(self) -> None:
        self.answer_key = {
            "q1": {"answer": "b", "topic": "Python Basics"},
            "q2": {"answer": "a", "topic": "Data Structures"},
            "q3": {"answer": "d", "topic": "Machine Learning"},
            "q4": {"answer": "c", "topic": "Statistics"},
            "q5": {"answer": "b", "topic": "Linear Algebra"},
        }

    def analyze(self, user_answers: Dict[str, str], questions: Optional[List[Dict]] = None) -> Dict:
        if not isinstance(user_answers, dict):
            raise ValueError("quiz answers must be an object of question_id -> answer")

        custom_key = {}
        if questions:
            for q in questions:
                qid = str(q.get("id", "")).strip()
                ans = str(q.get("correct", "")).strip().lower()
                topic = str(q.get("topic", "General")).strip() or "General"
                if qid and ans:
                    custom_key[qid] = {"answer": ans, "topic": topic}

        active_key = custom_key or self.answer_key
        total_questions = len(active_key)
        correct_count = 0
        wrong_topics: List[str] = []

        for qid, qmeta in active_key.items():
            submitted = str(user_answers.get(qid, "")).strip().lower()
            expected = str(qmeta["answer"]).strip().lower()
            if submitted == expected:
                correct_count += 1
            else:
                wrong_topics.append(qmeta["topic"])

        score_percentage = round((correct_count / total_questions) * 100, 2) if total_questions else 0.0
        weak_topic_counter = Counter(wrong_topics)
        weak_topics = [topic for topic, _ in weak_topic_counter.most_common()]

        return {
            "total_questions": total_questions,
            "correct_answers": correct_count,
            "score_percentage": score_percentage,
            "weak_topics": weak_topics,
            "topic_errors": dict(weak_topic_counter),
        }
