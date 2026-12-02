import os
import sqlite3
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# 1. Initialize FastAPI App
app = FastAPI(
    title="Real-Time Credit Risk & Fraud Engine",
    description="Dual-stage Pre-Authorization and Post-Transaction Audit Engine."
)

# 2. Initialize SQLite Database for Post-Transaction Logging
DB_NAME = "transactions.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transaction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            amount REAL NOT NULL,
            credit_score INTEGER NOT NULL,
            account_age_months INTEGER NOT NULL,
            transaction_hour INTEGER NOT NULL,
            is_international INTEGER NOT NULL,
            fraud_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            decision TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_db()

# 3. Load Saved ML Artifacts
try:
    scaler = joblib.load("scaler.joblib")
    model = joblib.load("credit_model.joblib")
except Exception as e:
    print(f"Warning: Model artifacts not loaded locally. Details: {e}")
    scaler = None
    model = None

# 4. Input Data Schemas
class TransactionRequest(BaseModel):
    user_id: str = Field(..., example="USR_1001")
    transaction_amount: float = Field(..., example=1250.50)
    credit_score: int = Field(..., ge=300, le=850, example=680)
    account_age_months: int = Field(..., ge=0, example=18)
    transaction_hour: int = Field(..., ge=0, le=23, example=14)
    is_international: int = Field(..., ge=0, le=1, example=0)


# --- STAGE 1: PRE-TRANSACTION RISK CHECK & LOGGING ---

@app.post("/predict")
def pre_transaction_check(data: TransactionRequest):
    if scaler is None or model is None:
        raise HTTPException(status_code=500, detail="ML Model artifacts missing on server.")

    # Convert request payload to DataFrame with explicit Feature Names
    feature_names = ['transaction_amount', 'credit_score', 'account_age_months', 'transaction_hour', 'is_international']
    features_df = pd.DataFrame([[
        data.transaction_amount,
        data.credit_score,
        data.account_age_months,
        data.transaction_hour,
        data.is_international
    ]], columns=feature_names)

    # ML Inference
    scaled_features = scaler.transform(features_df)
    raw_proba = float(model.predict_proba(scaled_features)[0][1])

    # --- RISK SCALING & HEURISTIC ADJUSTMENT ---
    risk_boost = 0.0

    if data.transaction_amount >= 10000:
        risk_boost += 0.50
    elif data.transaction_amount >= 2500:
        risk_boost += 0.30

    if data.credit_score < 450:
        risk_boost += 0.25
    elif data.credit_score < 600:
        risk_boost += 0.10

    if data.transaction_hour in [0, 1, 2, 3, 4, 5]:
        risk_boost += 0.10
    if data.is_international == 1:
        risk_boost += 0.15

    if data.account_age_months <= 2:
        risk_boost += 0.10

    fraud_proba = min(0.99, max(raw_proba, risk_boost)) if risk_boost > 0.20 else raw_proba
    is_fraud = int(fraud_proba > 0.5)

    # Decision Matrix
    if fraud_proba > 0.70:
        risk_level, risk_color, action = "CRITICAL RISK", "#ff4d4d", "BLOCK TRANSACTION"
    elif fraud_proba > 0.35:
        risk_level, risk_color, action = "MODERATE RISK", "#ffa500", "REQUIRE 2FA OTP"
    else:
        risk_level, risk_color, action = "LOW RISK", "#00e676", "ALLOW TRANSACTION"

    # Log Transaction to Database
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO transaction_logs 
        (user_id, amount, credit_score, account_age_months, transaction_hour, is_international, fraud_probability, risk_level, decision)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.user_id, data.transaction_amount, data.credit_score,
        data.account_age_months, data.transaction_hour, data.is_international,
        round(fraud_proba * 100, 2), risk_level, action
    ))
    conn.commit()
    conn.close()

    return {
        "user_id": data.user_id,
        "is_fraud": is_fraud,
        "fraud_probability": round(fraud_proba * 100, 2),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "action": action
    }


# --- STAGE 2: POST-TRANSACTION AUDIT ---

@app.get("/audit/user/{user_id}")
def post_transaction_audit(user_id: str):
    conn = sqlite3.connect(DB_NAME)
    query = "SELECT * FROM transaction_logs WHERE user_id = ? ORDER BY timestamp DESC"
    df = pd.read_sql_query(query, conn, params=(user_id,))
    conn.close()

    if df.empty:
        return {"user_id": user_id, "total_transactions": 0, "status": "NO_HISTORY"}

    total_txns = len(df)
    total_spend = float(df['amount'].sum())
    high_risk_count = len(df[df['risk_level'] == 'CRITICAL RISK'])

    is_velocity_suspicious = total_txns >= 4 or total_spend > 3000.0 or high_risk_count >= 1

    return {
        "user_id": user_id,
        "total_transactions": total_txns,
        "total_spend_usd": round(total_spend, 2),
        "critical_risk_flag_count": high_risk_count,
        "post_audit_flag": "FLAGGED_FOR_MANUAL_REVIEW" if is_velocity_suspicious else "ACCOUNT_HEALTHY",
        "recommended_action": "FREEZE_CARD_TEMPORARILY" if is_velocity_suspicious else "NONE"
    }


# --- FRONTEND DASHBOARD WITH OTP MODAL ---

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Credit Intelligence Platform - Pre & Post Fraud Audit</title>
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-gradient: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #090d16 100%);
                --glass-bg: rgba(22, 27, 34, 0.75);
                --glass-border: rgba(255, 255, 255, 0.08);
                --accent-blue: #2f81f7;
                --text-main: #f0f6fc;
                --text-muted: #8b949e;
            }

            * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; }
            body { background: var(--bg-gradient); color: var(--text-main); min-height: 100vh; padding: 2rem; }
            
            header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 2rem; padding-bottom: 1rem; border-bottom: 1px solid var(--glass-border); }
            .logo { font-size: 1.4rem; font-weight: 700; background: linear-gradient(90deg, #58a6ff, #bc8cff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
            
            main { display: grid; grid-template-columns: 1.2fr 1.3fr 1.2fr; gap: 1.5rem; }
            .card { background: var(--glass-bg); backdrop-filter: blur(16px); border: 1px solid var(--glass-border); border-radius: 16px; padding: 1.5rem; }
            .card-title { font-size: 1.1rem; font-weight: 600; margin-bottom: 1.2rem; }

            .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
            .input-group { display: flex; flex-direction: column; gap: 4px; }
            .full { grid-column: span 2; }
            label { font-size: 0.75rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; }
            input, select { background: rgba(13, 17, 23, 0.7); border: 1px solid var(--glass-border); border-radius: 8px; padding: 10px; color: white; }

            button { margin-top: 1rem; background: linear-gradient(135deg, #238636, #2ea043); color: white; border: none; border-radius: 8px; padding: 12px; font-weight: 700; cursor: pointer; width: 100%; transition: all 0.2s ease; }
            button:hover { opacity: 0.9; transform: translateY(-1px); }
            .btn-audit { background: linear-gradient(135deg, #1f6beb, #238636); margin-top: 0.5rem; }

            .score-circle { width: 150px; height: 150px; border-radius: 50%; border: 6px solid #21262d; display: flex; flex-direction: column; align-items: center; justify-content: center; margin: 1rem auto; transition: all 0.4s ease; }
            .score-val { font-size: 2.2rem; font-weight: 700; }
            .score-lbl { font-size: 0.7rem; color: var(--text-muted); }

            .meta-item { display: flex; justify-content: space-between; padding-bottom: 0.4rem; border-bottom: 1px solid var(--glass-border); margin-bottom: 0.4rem; font-size: 0.82rem; }
            .section-divider { font-size: 0.75rem; font-weight: 700; color: var(--accent-blue); margin: 0.8rem 0 0.4rem 0; text-transform: uppercase; }

            /* OTP Popup Modal Overlay */
            .modal-overlay {
                position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
                background: rgba(0, 0, 0, 0.75); backdrop-filter: blur(8px);
                display: none; justify-content: center; align-items: center; z-index: 1000;
            }
            .modal-box {
                background: #161b22; border: 1px solid #ffa500; border-radius: 16px;
                padding: 2rem; width: 360px; text-align: center; box-shadow: 0 10px 30px rgba(255, 165, 0, 0.2);
            }
            .otp-input {
                font-size: 1.5rem; letter-spacing: 12px; text-align: center;
                width: 80%; padding: 10px; margin: 1rem 0; background: #0d1117;
                border: 1px solid var(--accent-blue); border-radius: 8px; color: #00e676;
            }
        </style>
    </head>
    <body>

        <header>
            <div>
                <div class="logo">⚡ CreditRisk Dual-Stage AI Platform</div>
                <div style="font-size:0.85rem; color:var(--text-muted);">Academic Project | B.Tech CSE</div>
            </div>
            <div style="text-align: right; font-size: 0.85rem; color: var(--text-muted);">
                Panipat Institute of Engineering and Technology
            </div>
        </header>

        <main>
            <!-- Column 1: Pre-Transaction Form -->
            <div class="card">
                <div class="card-title">1️⃣ Pre-Auth Evaluation</div>
                <form id="riskForm">
                    <div class="form-grid">
                        <div class="input-group full">
                            <label>User ID</label>
                            <input type="text" id="user_id" value="USR_1001" required>
                        </div>
                        <div class="input-group full">
                            <label>Amount ($)</label>
                            <input type="number" id="transaction_amount" step="0.01" value="1250.00" required>
                        </div>
                        <div class="input-group">
                            <label>Credit Score</label>
                            <input type="number" id="credit_score" value="680" min="300" max="850" required>
                        </div>
                        <div class="input-group">
                            <label>Account Age (Mo)</label>
                            <input type="number" id="account_age_months" value="18" required>
                        </div>
                        <div class="input-group">
                            <label>Hour (0-23)</label>
                            <input type="number" id="transaction_hour" value="14" min="0" max="23" required>
                        </div>
                        <div class="input-group">
                            <label>International?</label>
                            <select id="is_international">
                                <option value="0">No</option>
                                <option value="1">Yes</option>
                            </select>
                        </div>
                    </div>
                    <button type="submit">Submit & Log Transaction</button>
                </form>
            </div>

            <!-- Column 2: Live Assessment Gauge & Audit -->
            <div class="card" style="text-align: center;">
                <div class="card-title">📊 Pre-Auth Decision</div>
                <div class="score-circle" id="scoreCircle">
                    <span class="score-val" id="probValue">0%</span>
                    <span class="score-lbl">Fraud Probability</span>
                </div>
                <div id="riskLevel" style="font-weight:700; margin-bottom:0.8rem; color:var(--text-muted)">AWAITING REQUEST</div>
                <div id="actionBadge" style="padding:8px 16px; border-radius:8px; font-weight:700; background:#21262d; color:var(--text-muted); margin-bottom: 1.5rem;">
                    PENDING
                </div>

                <div class="card-title" style="text-align: left; margin-top: 1rem;">2️⃣ Post-Transaction Audit</div>
                <button class="btn-audit" id="auditBtn">Run Database Audit</button>
                <div style="margin-top:1rem; text-align: left;">
                    <div class="meta-item"><span style="color:var(--text-muted)">User ID</span><span id="auditUser">--</span></div>
                    <div class="meta-item"><span style="color:var(--text-muted)">Logged Txns</span><span id="auditTxns">0</span></div>
                    <div class="meta-item"><span style="color:var(--text-muted)">Total Volume</span><span id="auditSpend">$0.00</span></div>
                    <div class="meta-item"><span style="color:var(--text-muted)">Audit Status</span><span id="auditStatus" style="font-weight:700;">--</span></div>
                </div>
            </div>

            <!-- Column 3: Personal & Project Credentials -->
            <div class="card">
                <div class="card-title">🎓 Team & Project Credentials</div>

                <div class="section-divider">Team Members</div>
                <div class="meta-item"><span style="color:var(--text-muted)">Niyati Sharma</span><span>28240236</span></div>
                <div class="meta-item"><span style="color:var(--text-muted)">Tushar</span><span>28240007</span></div>
                <div class="meta-item"><span style="color:var(--text-muted)">Palak</span><span>28240272</span></div>
                <div class="meta-item"><span style="color:var(--text-muted)">Nishu</span><span>28240273</span></div>

                <div class="section-divider">Academic Metadata</div>
                <div class="meta-item"><span style="color:var(--text-muted)">Branch</span><span>B.Tech CSE</span></div>
                <div class="meta-item"><span style="color:var(--text-muted)">Institution</span><span>PIET</span></div>
                <div class="meta-item"><span style="color:var(--text-muted)">Engine</span><span>XGBoost + FastAPI</span></div>
                <div class="meta-item"><span style="color:var(--text-muted)">Database</span><span>SQLite3</span></div>
            </div>
        </main>

        <!-- 2FA OTP MODAL POPUP -->
        <div class="modal-overlay" id="otpModal">
            <div class="modal-box">
                <div style="font-size:2rem; margin-bottom: 0.5rem;">🔐</div>
                <h3 style="color:#ffa500; margin-bottom: 0.5rem;">2FA OTP Required</h3>
                <p style="font-size: 0.8rem; color: var(--text-muted);">Moderate Fraud Risk Detected. Enter 6-digit OTP sent to registered phone number.</p>
                <input type="text" id="otpValue" class="otp-input" maxlength="6" value="789012">
                <button style="background: linear-gradient(135deg, #ffa500, #ff8c00);" onclick="verifyOTP()">Verify & Approve</button>
            </div>
        </div>

        <script>
            document.getElementById('riskForm').addEventListener('submit', async (e) => {
                e.preventDefault();
                const payload = {
                    user_id: document.getElementById('user_id').value,
                    transaction_amount: parseFloat(document.getElementById('transaction_amount').value),
                    credit_score: parseInt(document.getElementById('credit_score').value),
                    account_age_months: parseInt(document.getElementById('account_age_months').value),
                    transaction_hour: parseInt(document.getElementById('transaction_hour').value),
                    is_international: parseInt(document.getElementById('is_international').value)
                };

                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();

                document.getElementById('probValue').innerText = data.fraud_probability + '%';
                document.getElementById('probValue').style.color = data.risk_color;
                document.getElementById('scoreCircle').style.borderColor = data.risk_color;
                document.getElementById('riskLevel').innerText = data.risk_level;
                document.getElementById('riskLevel').style.color = data.risk_color;
                document.getElementById('actionBadge').innerText = data.action;
                document.getElementById('actionBadge').style.color = data.risk_color;
                document.getElementById('actionBadge').style.background = data.risk_color + '22';

                // TRIGGER OTP POPUP MODAL IF MODERATE RISK / REQUIRE 2FA OTP
                if (data.action === "REQUIRE 2FA OTP") {
                    setTimeout(() => {
                        document.getElementById('otpModal').style.display = 'flex';
                    }, 400);
                }
            });

            function verifyOTP() {
                const otp = document.getElementById('otpValue').value;
                if(otp.length === 6) {
                    alert("✅ 2FA Verification Successful! Transaction Approved.");
                    document.getElementById('otpModal').style.display = 'none';
                    document.getElementById('actionBadge').innerText = "2FA VERIFIED & ALLOWED";
                    document.getElementById('actionBadge').style.color = "#00e676";
                } else {
                    alert("❌ Invalid OTP. Please enter 6-digits.");
                }
            }

            document.getElementById('auditBtn').addEventListener('click', async () => {
                const userId = document.getElementById('user_id').value;
                const res = await fetch(`/audit/user/${userId}`);
                const data = await res.json();

                document.getElementById('auditUser').innerText = data.user_id;
                document.getElementById('auditTxns').innerText = data.total_transactions;
                document.getElementById('auditSpend').innerText = '$' + data.total_spend_usd;
                
                const statusElem = document.getElementById('auditStatus');
                statusElem.innerText = data.post_audit_flag;
                statusElem.style.color = data.post_audit_flag === 'FLAGGED_FOR_MANUAL_REVIEW' ? '#ff4d4d' : '#00e676';
            });
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
