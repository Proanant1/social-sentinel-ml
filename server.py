# server.py - Social Sentinel Guard Cloud ML Engine (Fully Fixed)

import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from typing import Dict, Any, List
from datetime import datetime

# ---------------- APP CONFIG ----------------

app = FastAPI(
    title="Social Sentinel Guard ML API",
    description="Cloud AI engine for fake profile, bot and impersonation detection",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# ✅ CORS FIX FOR CHROME EXTENSION
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex="chrome-extension://.*",
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# ✅ PREFLIGHT HANDLER (Fixes Failed OPTIONS request)
@app.options("/{path:path}")
async def preflight_handler(path: str, request: Request):
    return {}

# ✅ ROOT ENDPOINT (Stops 404 spam)
@app.get("/")
def home():
    return {"status": "Social Sentinel Guard API is LIVE ✅"}

# ---------------- DATA MODELS ----------------

class FeaturePayload(BaseModel):
    features: Dict[str, Any]

class TrainPayload(BaseModel):
    label: str
    features: Dict[str, Any]

class ReportPayload(BaseModel):
    features: Dict[str, Any]
    ml: Dict[str, Any]

# ---------------- CORE AI ENGINE ----------------

def compute_scores(f: Dict[str, Any]):
    risk = 0.0
    bot_prob = 0.0
    impersonation = 0.0

    details = []
    impersonation_alerts = []
    osint_notes = []

    followers = f.get("followerCount") or f.get("connectionsApprox")
    following = f.get("followingCount")
    age = f.get("accountAgeDays")
    bio_len = f.get("bioLength") or f.get("aboutLength") or 0
    has_photo = f.get("hasProfilePhoto")
    entropy = f.get("usernameEntropy") or 0
    headline = (f.get("headline") or "").lower()
    name = (f.get("fullName") or "").lower()

    # --- RISK HEURISTICS ---

    if age and age < 30:
        risk += 0.4
        bot_prob += 0.4
        details.append("Account is very new")

    if followers and following and followers < 50 and following > 200:
        risk += 0.3
        bot_prob += 0.4
        details.append("Abnormal follower / following ratio")

    if not has_photo:
        risk += 0.2
        details.append("Profile photo missing")

    if bio_len < 15:
        risk += 0.2
        details.append("Extremely short bio")

    if entropy > 4.0:
        risk += 0.3
        bot_prob += 0.3
        details.append("Username seems auto-generated")

    # --- IMPERSONATION ---

    if "official" in name or "support" in name:
        impersonation += 0.4
        impersonation_alerts.append("Suspicious brand-style naming")

    if "ceo" in headline and (followers and followers < 100):
        impersonation += 0.4
        impersonation_alerts.append("Claims high role but low reach")

    # --- OSINT ---

    if followers:
        osint_notes.append(f"Estimated reach: {followers}")
    if headline:
        osint_notes.append(f"Claims role: {headline}")
    if age:
        osint_notes.append(f"Account age: {age} days")

    return {
        "riskScore": min(1.0, risk),
        "botProbability": min(1.0, bot_prob),
        "impersonationRisk": min(1.0, impersonation),
        "details": details,
        "impersonationAlerts": impersonation_alerts,
        "osintInsights": osint_notes
    }

# ---------------- API ROUTES ----------------

@app.post("/score")
def score_account(payload: FeaturePayload):
    return compute_scores(payload.features)


@app.post("/train")
def train_account(payload: TrainPayload):
    print("Training stored:", payload.label)
    return {"ok": True}


@app.post("/report")
def generate_report(payload: ReportPayload):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from io import BytesIO

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    f = payload.features
    ml = payload.ml

    y = height - 40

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
    c.drawString(40, y, f"Risk Score: {round(ml.get('riskScore', 0)*100)}%")
    y -= 12
    c.drawString(40, y, f"Bot Probability: {round(ml.get('botProbability', 0)*100)}%")
    y -= 12
    c.drawString(40, y, f"Impersonation Risk: {round(ml.get('impersonationRisk', 0)*100)}%")

    y -= 20
    c.drawString(40, y, "Key Findings:")
    y -= 15

    for d in ml.get("details", []):
        c.drawString(50, y, f"- {d}")
        y -= 12

    y -= 10
    c.drawString(40, y, "OSINT Insights:")
    y -= 15

    for o in ml.get("osintInsights", []):
        c.drawString(50, y, f"- {o}")
        y -= 12

    c.save()

    pdf = buffer.getvalue()
    buffer.close()

    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=sentinel_report.pdf"}
    )

# ---------------- CLOUD RUNNER ----------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
