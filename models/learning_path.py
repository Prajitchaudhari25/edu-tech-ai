from typing import Dict, List


class LearningPathGenerator:
    """Builds a personalized learning path based on learner signals."""

    def generate(self, quiz_score: float, attention_score: float, weak_topics: List[str]) -> Dict:
        weak_topics = weak_topics or []

        if quiz_score < 40:
            difficulty_level = "Beginner"
            pace = "Slow and foundational"
        elif quiz_score < 75:
            difficulty_level = "Intermediate"
            pace = "Balanced progression"
        else:
            difficulty_level = "Advanced"
            pace = "Fast-paced challenge"

        strategy = []

        if attention_score < 50:
            strategy.append("Use 20-minute focused sessions with short breaks.")
            strategy.append("Reduce distractions and use active note-taking.")
        elif attention_score < 75:
            strategy.append("Use mixed practice: videos, coding tasks, and quick recaps.")
        else:
            strategy.append("Use project-based learning and timed quizzes.")

        if weak_topics:
            strategy.append(f"Prioritize weak topics first: {', '.join(weak_topics)}.")
            strategy.append("Apply spaced repetition for weak-topic reinforcement.")

        if quiz_score >= 75 and attention_score >= 75:
            strategy.append("Advance to capstone-style assignments after each module.")

        return {
            "recommended_difficulty": difficulty_level,
            "learning_pace": pace,
            "focus_topics": weak_topics,
            "study_strategy": strategy,
        }
