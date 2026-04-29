import os
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request

from database.db import init_db, save_student_progress
from models.attention_monitor import AttentionMonitor
from models.learning_path import LearningPathGenerator
from models.quiz_analyzer import QuizAnalyzer
from models.recommendation_engine import CourseRecommendationEngine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "database", "courses_dataset.csv")

app = Flask(__name__, template_folder="templates", static_folder="static")

recommendation_engine = CourseRecommendationEngine(DATASET_PATH)
attention_monitor = AttentionMonitor()
quiz_analyzer = QuizAnalyzer()
learning_path_generator = LearningPathGenerator()
init_db()


@app.errorhandler(Exception)
def handle_exception(error: Exception):
    status_code = 500
    if isinstance(error, ValueError):
        status_code = 400

    return (
        jsonify(
            {
                "success": False,
                "error": str(error),
            }
        ),
        status_code,
    )


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/courses", methods=["GET"])
def courses():
    payload = [
        {
            "course_id": str(r.get("course_id", "")),
            "title": str(r.get("title", "")),
            "description": str(r.get("description", "")),
            "topic": str(r.get("topic", "")),
            "difficulty": str(r.get("difficulty", "")),
            "tags": str(r.get("tags", "")),
        }
        for r in recommendation_engine.rows
    ]
    return jsonify({"success": True, "courses": payload})


@app.route("/recommend", methods=["POST"])
def recommend():
    payload = request.get_json(silent=True) or {}
    interests = str(payload.get("interests", "")).strip()
    if not interests:
        raise ValueError("'interests' is required")

    recommendations = recommendation_engine.recommend_courses(interests, top_n=5)
    return jsonify({"success": True, "recommendations": recommendations})


@app.route("/quiz", methods=["POST"])
def quiz():
    payload = request.get_json(silent=True) or {}
    answers = payload.get("answers")
    if answers is None:
        raise ValueError("'answers' is required")

    questions = payload.get("questions")
    analysis = quiz_analyzer.analyze(answers, questions=questions)
    return jsonify({"success": True, "analysis": analysis})


@app.route("/attention", methods=["POST"])
def attention():
    payload = request.get_json(silent=True) or {}
    result = attention_monitor.analyze(payload)
    return jsonify({"success": True, **result})


@app.route("/learning_path", methods=["POST"])
def learning_path():
    payload = request.get_json(silent=True) or {}

    if "quiz_score" not in payload or "attention_score" not in payload:
        raise ValueError("'quiz_score' and 'attention_score' are required")

    quiz_score = float(payload.get("quiz_score"))
    attention_score = float(payload.get("attention_score"))
    weak_topics: List[str] = payload.get("weak_topics", [])

    path = learning_path_generator.generate(
        quiz_score=quiz_score,
        attention_score=attention_score,
        weak_topics=weak_topics,
    )
    return jsonify({"success": True, "learning_path": path})


@app.route("/save", methods=["POST"])
def save():
    payload: Dict[str, Any] = request.get_json(silent=True) or {}

    required_fields = ["student_id", "quiz_score", "attention_score", "recommended_courses"]
    for field in required_fields:
        if field not in payload:
            raise ValueError(f"'{field}' is required")

    record_id = save_student_progress(
        student_id=str(payload["student_id"]),
        quiz_score=float(payload["quiz_score"]),
        attention_score=float(payload["attention_score"]),
        recommended_courses=payload["recommended_courses"],
    )

    return jsonify({"success": True, "message": "Progress saved", "record_id": record_id})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
