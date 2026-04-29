async function postJson(url, body) {
    const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    return await res.json();
}

function safeParse(text, fallback = {}) {
    try {
        return JSON.parse(text);
    } catch {
        return fallback;
    }
}

function show(id, data) {
    document.getElementById(id).textContent = JSON.stringify(data, null, 2);
}

async function getRecommendations() {
    const interests = document.getElementById("interests").value;
    const data = await postJson("/recommend", { interests });
    show("recommendationResult", data);
}

async function analyzeQuiz() {
    const answers = safeParse(document.getElementById("quizAnswers").value, {});
    const data = await postJson("/quiz", { answers });
    show("quizResult", data);
}

async function checkAttention() {
    const payload = safeParse(document.getElementById("attentionPayload").value, {});
    const data = await postJson("/attention", payload);
    show("attentionResult", data);
}

async function generateLearningPath() {
    const payload = safeParse(document.getElementById("learningPayload").value, {});
    const data = await postJson("/learning_path", payload);
    show("learningPathResult", data);
}

async function saveProgress() {
    const payload = safeParse(document.getElementById("savePayload").value, {});
    const data = await postJson("/save", payload);
    show("saveResult", data);
}
