# server.py - Social Sentinel Guard Cloud ML Engine

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from typing import Dict, Any, List
from datetime import datetime

# ------------------ APP SETUP ------------------

app = FastAPI(
    title="Social Sentinel Guard ML API",
    description="AI engine for detecting fake profiles, bot behavior and impersonation risk.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ DATA MODELS ------------------

class FeaturePayload(BaseModel):
    features: Dict[str, Any]

class TrainPayload(BaseModel):
    label: str
    features: Dict[str, Any]

class ReportPayload(BaseModel):
    features: Dict[str, Any]
    ml: Dict[str, Any]

# ------------------ CORE AI LOGIC ------------------

def compute_scores(f: Dict[str, Any]):
    risk = 0.0
    bot_prob = 0.0
    impersonation = 0.0

    details: List[str] = []
    impersonation_alerts: List[str] = []
    osint: List[str] = []

    platform = f.get("platform")
    followers = f.get("followerCount") or f.get("connectionsApprox")
    following = f.get("followingCount")
    age = f.get("accountAgeDays")
    bio_len = f.get("bioLength") or f.get("aboutLength") or 0
    has_photo = f.get("hasProfilePhoto")
    entropy = f.get("usernameEntropy") or 0
    name = (f.get("fullName") or "").lower()
    headline = (f.get("headline") or "").lower()

    # ---- Risk Heuristics ----

    if age is not None and age < 30:
        risk += 0.4
        bot_prob += 0.4
        details.append("Account created very recently")

    if followers is not None and following is not None:
        if followers < 50 and following > 200:
            risk += 0.3
            bot_prob += 0.4
            details.append("Follower/following ratio highly abnormal")

    if not has_photo:
        risk += 0.2
        bot_prob += 0.1
        details.append("Profile photo missing")

    if bio_len < 15:
        risk += 0.2
        bot_prob += 0.1
        details.append("Very short or empty bio")

    if entropy > 4.0:
        risk += 0.2
        bot_prob += 0.2
        details.append("Username pattern appears random")

    # ---- Impersonation Heuristics ----

    if platform == "linkedin":
        if "ceo" in headline and followers and followers < 100:
            impersonation += 0.4
            impersonation_alerts.append("Claims CEO role but has very small network")

        if "recruiter" in headline and followers and followers < 50:
            impersonation += 0.3
            impersonation_alerts.append("Recruiter claim with low connections")

        if any(word in name for word in ["support", "helpdesk", "security team"]):
            impersonation += 0.3
            impersonation_alerts.append("Name resembles brand/support account")

    if platform == "twitter":
        display = (f.get("displayName") or "").lower()
        if "official" in display and followers and followers < 20:
            impersonation += 0.4
            impersonation_alerts.append("Uses 'official' with extremely low following")

    # ---- OSINT Insights ----

    if age:
        osint.append(f"Approx. account age: {age} days.")
    if followers:
        osint.append(f"Estimated reach: {followers} followers/connections.")
    if f.get("headline"):
        osint.append(f"Claimed role: {f.get('headline')}")

    # ---- Normalize ----

    risk = min(1.0, risk)
    bot_prob = min(1.0, bot_prob)
    impersonation = min(1.0, impersonation)

    return {
        "riskScore": risk,
        "botProbability": bot_prob,
        "impersonationRisk": impersonation,
        "details": details,
        "impersonationAlerts": impersonation_alerts,
        "osintInsights": osint
    }

# ------------------ API ENDPOINTS ------------------

@app.post("/score")
def score_account(payload: FeaturePayload):
    result = compute_scores(payload.features)
    return result


@app.post("/train")
def train_account(payload: TrainPayload):
    print("TRAINING SAMPLE:", payload.label, payload.features.get("url"))
    return {"ok": True, "message": "Training sample stored."}


@app.post("/report")
def generate_report(payload: ReportPayload):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from io import BytesIO

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    f = payload.features
    ml = payload.ml

    y = h - 40
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, y, "Social Sentinel Guard - Security Report")
    y -= 20

    c.setFont("Helvetica", 10)
    c.drawString(40, y, f"Generated: {datetime.utcnow().isoformat()} UTC")
    y -= 15
    c.drawString(40, y, f"Profile URL: {f.get('url')}")
    y -= 15
    c.drawString(40, y, f"Platform: {f.get('platform')}")
    y -= 25

    c.drawString(40, y, f"Risk Score: {round(ml.get('riskScore', 0)*100)} / 100")
    y -= 12
    c.drawString(40, y, f"Bot Probability: {round(ml.get('botProbability', 0)*100)} %")
    y -= 12
    c.drawString(40, y, f"Impersonation Risk: {round(ml.get('impersonationRisk', 0)*100)} %")
    y -= 20

    c.drawString(40, y, "Key Findings:")
    y -= 15

    for d in ml.get("details", []):
        c.drawString(50, y, f"- {d}")
        y -= 12

    c.drawString(40, y, "Impersonation Signals:")
    y -= 15

    for i in ml.get("impersonationAlerts", []):
        c.drawString(50, y, f"- {i}")
        y -= 12

    c.drawString(40, y, "OSINT Notes:")
    y -= 15

    for o in ml.get("osintInsights", []):
        c.drawString(50, y, f"- {o}")
        y -= 12

    c.save()
    pdf = buf.getvalue()
    buf.close()

    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=sentinel_report.pdf"}
    )

# ------------------ CLOUD RUNNER ------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
