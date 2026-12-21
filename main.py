import asyncio
import json
import os
import random
import sqlite3
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "krikbuzz.db")
JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-change-in-production")
JWT_ALGO = "HS256"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@krikbuzz.live")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
app = FastAPI(title="Krikbuzz Live")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'fan',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS matches (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            team_a TEXT NOT NULL,
            team_b TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'live',
            max_overs INTEGER NOT NULL DEFAULT 5
        );

        CREATE TABLE IF NOT EXISTS balls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            innings INTEGER NOT NULL,
            over_num INTEGER NOT NULL,
            ball_in_over INTEGER NOT NULL,
            batting_team TEXT NOT NULL,
            batter TEXT NOT NULL,
            bowler TEXT NOT NULL,
            runs INTEGER NOT NULL,
            extra INTEGER NOT NULL DEFAULT 0,
            is_legal INTEGER NOT NULL DEFAULT 1,
            is_wicket INTEGER NOT NULL DEFAULT 0,
            event_type TEXT NOT NULL,
            commentary TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(match_id, seq)
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            user_name TEXT NOT NULL,
            innings INTEGER NOT NULL,
            over_num INTEGER NOT NULL,
            bucket TEXT NOT NULL,
            points INTEGER,
            scored INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            UNIQUE(match_id, user_id, innings, over_num)
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            user_name TEXT NOT NULL,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    cur.execute(
        """
        INSERT OR IGNORE INTO matches (id, title, team_a, team_b, status, max_overs)
        VALUES ('demo', 'IND vs AUS - Live Demo T5', 'IND', 'AUS', 'live', 5)
        """
    )
    cur.execute("SELECT id FROM users WHERE email = ?", (ADMIN_EMAIL,))
    if not cur.fetchone():
        cur.execute(
            """
            INSERT INTO users (email, name, password_hash, role, created_at)
            VALUES (?, ?, ?, 'admin', ?)
            """,
            (ADMIN_EMAIL, "Match Admin", pwd_context.hash(ADMIN_PASSWORD), now_iso()),
        )
    conn.commit()
    conn.close()


class SignupBody(BaseModel):
    email: str
    password: str
    name: str


class LoginBody(BaseModel):
    email: str
    password: str


class PredictionBody(BaseModel):
    innings: int
    over: int
    bucket: str


class ChatBody(BaseModel):
    text: str


class AskBody(BaseModel):
    question: str


def create_token(user: Dict[str, Any]) -> str:
    payload = {
        "sub": str(user["id"]),
        "email": user["email"],
        "name": user["name"],
        "role": user["role"],
        "exp": datetime.now(timezone.utc) + timedelta(days=7),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)


def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
        return {
            "id": int(payload["sub"]),
            "email": payload["email"],
            "name": payload["name"],
            "role": payload["role"],
        }
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


class ConnectionManager:
    def __init__(self):
        self.rooms: Dict[str, List[WebSocket]] = defaultdict(list)

    async def connect(self, match_id: str, ws: WebSocket):
        await ws.accept()
        self.rooms[match_id].append(ws)

    def disconnect(self, match_id: str, ws: WebSocket):
        if ws in self.rooms[match_id]:
            self.rooms[match_id].remove(ws)

    async def broadcast(self, match_id: str, message: Dict[str, Any]):
        dead = []
        payload = json.dumps(message)
        for ws in list(self.rooms[match_id]):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(match_id, ws)


ws_manager = ConnectionManager()
chat_rate_windows: Dict[int, deque] = defaultdict(deque)

BANNED_WORDS = {
    "idiot", "stupid", "abuse", "kill", "hate", "trash", "fuck", "shit",
    "bitch", "bastard", "asshole", "scam", "moron", "loser", "dumb"
}


async def moderate_text(text: str) -> bool:
    lowered = text.lower()
    if any(w in lowered.split() for w in BANNED_WORDS) or any(w in lowered for w in ["kill you", "hate you"]):
        return True
    if not GROQ_API_KEY:
        return False
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a strict chat moderator for a cricket match. Reply ONLY with YES if the message contains abuse, slurs, harassment, or hate speech, otherwise reply ONLY with NO.",
                        },
                        {"role": "user", "content": text},
                    ],
                    "max_tokens": 3,
                    "temperature": 0,
                },
            )
            if r.status_code == 200:
                ans = r.json()["choices"][0]["message"]["content"].strip().upper()
                return ans.startswith("YES")
    except Exception:
        pass
    return False


async def generate_commentary(ball: Dict[str, Any]) -> str:
    if ball["is_wicket"]:
        fallback = f"OUT! {ball['bowler']} strikes and dismisses {ball['batter']}!"
    elif ball["event_type"] == "6":
        fallback = f"SIX! {ball['batter']} launches {ball['bowler']} into the stands!"
    elif ball["event_type"] == "4":
        fallback = f"FOUR! Crisp boundary from {ball['batter']} off {ball['bowler']}."
    elif ball["event_type"] == "wide":
        fallback = f"Wide ball from {ball['bowler']}, 1 extra run added."
    elif ball["runs"] == 0:
        fallback = f"Dot ball. Good tight delivery from {ball['bowler']} to {ball['batter']}."
    else:
        fallback = f"{ball['batter']} takes {ball['runs']} run(s) off {ball['bowler']}."

    if not GROQ_API_KEY:
        return fallback

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Write exactly one short, exciting cricket commentary line using ONLY the provided ball data. Do not invent any extra stats.",
                        },
                        {"role": "user", "content": json.dumps(ball)},
                    ],
                    "max_tokens": 40,
                    "temperature": 0.4,
                },
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip().replace('"', "")
    except Exception:
        pass
    return fallback


def compute_scorecard(match_id: str) -> Dict[str, Any]:
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM balls WHERE match_id = ? ORDER BY seq ASC", (match_id,))
    rows = cur.fetchall()
    conn.close()

    total_runs = 0
    wickets = 0
    legal_balls = 0
    batter_runs: Dict[str, int] = defaultdict(int)
    bowler_wkts: Dict[str, int] = defaultdict(int)
    innings = 1
    current_over = 1
    batting_team = "IND"

    for r in rows:
        total_runs += r["runs"] + r["extra"]
        wickets += r["is_wicket"]
        if r["is_legal"]:
            legal_balls += 1
        batter_runs[r["batter"]] += r["runs"]
        if r["is_wicket"]:
            bowler_wkts[r["bowler"]] += 1
        innings = r["innings"]
        current_over = r["over_num"]
        batting_team = r["batting_team"]

    overs_str = f"{legal_balls // 6}.{legal_balls % 6}"
    run_rate = round((total_runs / (legal_balls / 6)), 2) if legal_balls > 0 else 0.0
    top_batter = max(batter_runs.items(), key=lambda x: x[1]) if batter_runs else None
    top_bowler = max(bowler_wkts.items(), key=lambda x: x[1]) if bowler_wkts else None

    return {
        "match_id": match_id,
        "batting_team": batting_team,
        "innings": innings,
        "runs": total_runs,
        "wickets": wickets,
        "legal_balls": legal_balls,
        "overs": overs_str,
        "current_over": current_over,
        "run_rate": run_rate,
        "total_events": len(rows),
        "batter_runs": dict(batter_runs),
        "bowler_wickets": dict(bowler_wkts),
        "top_batter": {"name": top_batter[0], "runs": top_batter[1]} if top_batter else None,
        "top_bowler": {"name": top_bowler[0], "wickets": top_bowler[1]} if top_bowler else None,
    }


BUCKET_ORDER = ["0-5", "6-10", "11+"]


def runs_to_bucket(runs: int) -> str:
    if runs <= 5:
        return "0-5"
    if runs <= 10:
        return "6-10"
    return "11+"


def score_predictions_for_over(match_id: str, innings: int, over_num: int):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT COALESCE(SUM(runs + extra), 0) AS over_runs
        FROM balls
        WHERE match_id = ? AND innings = ? AND over_num = ?
        """,
        (match_id, innings, over_num),
    )
    over_runs = cur.fetchone()["over_runs"]
    actual_idx = BUCKET_ORDER.index(runs_to_bucket(over_runs))

    cur.execute(
        """
        SELECT id, bucket FROM predictions
        WHERE match_id = ? AND innings = ? AND over_num = ? AND scored = 0
        """,
        (match_id, innings, over_num),
    )
    for p in cur.fetchall():
        diff = abs(BUCKET_ORDER.index(p["bucket"]) - actual_idx)
        pts = 10 if diff == 0 else (3 if diff == 1 else 0)
        cur.execute("UPDATE predictions SET points = ?, scored = 1 WHERE id = ?", (pts, p["id"]))
    conn.commit()
    conn.close()


IND_BATTERS = ["Rohit", "Virat", "Surya", "Hardik", "Jadeja"]
AUS_BOWLERS = ["Starc", "Cummins", "Hazlewood", "Zampa", "Maxwell"]
OUTCOMES = [
    (0, 0, 1, 0, "0"),
    (1, 0, 1, 0, "1"),
    (2, 0, 1, 0, "2"),
    (4, 0, 1, 0, "4"),
    (6, 0, 1, 0, "6"),
    (0, 1, 0, 0, "wide"),
    (0, 0, 1, 1, "W"),
]
OUTCOME_WEIGHTS = [28, 30, 12, 12, 6, 6, 6]


async def emit_next_ball(match_id: str = "demo") -> Dict[str, Any]:
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM balls WHERE match_id = ? ORDER BY seq DESC LIMIT 1", (match_id,))
    last = cur.fetchone()

    if not last:
        seq, innings, over_num, ball_in_over = 1, 1, 1, 1
    else:
        seq = last["seq"] + 1
        innings = last["innings"]
        over_num = last["over_num"]
        cur.execute(
            """
            SELECT COUNT(*) AS c FROM balls
            WHERE match_id = ? AND innings = ? AND over_num = ? AND is_legal = 1
            """,
            (match_id, innings, over_num),
        )
        legal_in_over = cur.fetchone()["c"]
        if legal_in_over >= 6:
            score_predictions_for_over(match_id, innings, over_num)
            over_num += 1
            ball_in_over = 1
            if over_num > 5:
                cur.execute("DELETE FROM balls WHERE match_id = ?", (match_id,))
                cur.execute("DELETE FROM predictions WHERE match_id = ?", (match_id,))
                conn.commit()
                seq, innings, over_num, ball_in_over = 1, 1, 1, 1
        else:
            ball_in_over = legal_in_over + 1

    runs, extra, is_legal, is_wicket, event_type = random.choices(OUTCOMES, weights=OUTCOME_WEIGHTS, k=1)[0]
    batter = random.choice(IND_BATTERS)
    bowler = AUS_BOWLERS[(over_num - 1) % len(AUS_BOWLERS)]

    ball_data = {
        "type": "ball",
        "matchId": match_id,
        "seq": seq,
        "innings": innings,
        "over": over_num,
        "ball": ball_in_over,
        "batting_team": "IND",
        "batter": batter,
        "bowler": bowler,
        "runs": runs,
        "extra": extra,
        "is_legal": is_legal,
        "is_wicket": is_wicket,
        "event_type": event_type,
        "created_at": now_iso(),
    }

    commentary = f"{event_type.upper()}! {batter} vs {bowler}."
    cur.execute(
        """
        INSERT INTO balls (
            match_id, seq, innings, over_num, ball_in_over, batting_team,
            batter, bowler, runs, extra, is_legal, is_wicket, event_type, commentary, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            match_id, seq, innings, over_num, ball_in_over, "IND",
            batter, bowler, runs, extra, is_legal, is_wicket, event_type, commentary, ball_data["created_at"],
        ),
    )
    conn.commit()
    conn.close()

    ball_data["commentary"] = commentary
    ball_data["scorecard"] = compute_scorecard(match_id)

    await ws_manager.broadcast(match_id, ball_data)
    asyncio.create_task(_enrich_commentary(match_id, seq, ball_data))
    return ball_data


async def _enrich_commentary(match_id: str, seq: int, ball_data: Dict[str, Any]):
    ai_line = await generate_commentary(ball_data)
    conn = get_db()
    conn.execute("UPDATE balls SET commentary = ? WHERE match_id = ? AND seq = ?", (ai_line, match_id, seq))
    conn.commit()
    conn.close()
    await ws_manager.broadcast(match_id, {"type": "commentary", "seq": seq, "commentary": ai_line})


async def simulator_loop():
    await asyncio.sleep(1)
    while True:
        try:
            await emit_next_ball("demo")
        except Exception as e:
            print("Simulator error:", e)
        await asyncio.sleep(3)


@app.on_event("startup")
async def on_startup():
    init_db()
    asyncio.create_task(simulator_loop())


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/auth/signup")
def signup(body: SignupBody):
    conn = get_db()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (email, name, password_hash, role, created_at) VALUES (?, ?, ?, 'fan', ?)",
            (body.email.lower().strip(), body.name.strip(), pwd_context.hash(body.password), now_iso()),
        )
        conn.commit()
        user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=409, detail="Email already registered")
    conn.close()
    user = {"id": user_id, "email": body.email.lower().strip(), "name": body.name.strip(), "role": "fan"}
    return {"token": create_token(user), "user": user}


@app.post("/api/auth/login")
def login(body: LoginBody):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE email = ?", (body.email.lower().strip(),))
    row = cur.fetchone()
    conn.close()
    if not row or not pwd_context.verify(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    user = {"id": row["id"], "email": row["email"], "name": row["name"], "role": row["role"]}
    return {"token": create_token(user), "user": user}


@app.get("/api/matches")
def get_matches():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM matches")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    for m in rows:
        m["scorecard"] = compute_scorecard(m["id"])
    return {"matches": rows}


@app.get("/api/matches/{match_id}/balls")
def get_balls(match_id: str, since: int = Query(0, ge=0)):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM balls WHERE match_id = ? AND seq > ? ORDER BY seq ASC", (match_id, since))
    rows = cur.fetchall()
    conn.close()
    balls = [
        {
            "type": "ball",
            "matchId": r["match_id"],
            "seq": r["seq"],
            "innings": r["innings"],
            "over": r["over_num"],
            "ball": r["ball_in_over"],
            "batting_team": r["batting_team"],
            "batter": r["batter"],
            "bowler": r["bowler"],
            "runs": r["runs"],
            "extra": r["extra"],
            "is_legal": r["is_legal"],
            "is_wicket": r["is_wicket"],
            "event_type": r["event_type"],
            "commentary": r["commentary"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return {"balls": balls}


@app.post("/api/matches/{match_id}/predictions")
def create_prediction(match_id: str, body: PredictionBody, user: Dict[str, Any] = Depends(get_current_user)):
    if body.bucket not in BUCKET_ORDER:
        raise HTTPException(status_code=400, detail="bucket must be one of: 0-5, 6-10, 11+")
    score = compute_scorecard(match_id)
    if body.innings < score["innings"] or (body.innings == score["innings"] and body.over <= score["current_over"]):
        raise HTTPException(status_code=409, detail="Over already started; predictions are locked")

    conn = get_db()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO predictions (match_id, user_id, user_name, innings, over_num, bucket, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (match_id, user["id"], user["name"], body.innings, body.over, body.bucket, now_iso()),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=409, detail="Duplicate prediction for this over")
    conn.close()
    return {"status": "saved", "innings": body.innings, "over": body.over, "bucket": body.bucket}


@app.get("/api/matches/{match_id}/leaderboard")
def get_leaderboard(match_id: str):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT user_id, user_name, COALESCE(SUM(points), 0) AS total_points, COUNT(*) AS predictions
        FROM predictions
        WHERE match_id = ?
        GROUP BY user_id, user_name
        ORDER BY total_points DESC
        LIMIT 20
        """,
        (match_id,),
    )
    leaders = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {"leaderboard": leaders}


@app.post("/api/matches/{match_id}/chat")
async def post_chat(match_id: str, body: ChatBody, user: Dict[str, Any] = Depends(get_current_user)):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    now_ts = time.time()
    q = chat_rate_windows[user["id"]]
    while q and now_ts - q[0] > 10:
        q.popleft()
    if len(q) >= 5:
        raise HTTPException(status_code=429, detail="Rate limit exceeded (5 messages per 10 seconds)")
    q.append(now_ts)

    if await moderate_text(text):
        raise HTTPException(status_code=422, detail="Message blocked by AI moderation")

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chat_messages (match_id, user_id, user_name, text, created_at) VALUES (?, ?, ?, ?, ?)",
        (match_id, user["id"], user["name"], text, now_iso()),
    )
    conn.commit()
    msg_id = cur.lastrowid
    conn.close()

    msg = {"type": "chat", "id": msg_id, "matchId": match_id, "user": user["name"], "text": text, "created_at": now_iso()}
    await ws_manager.broadcast(match_id, msg)
    return msg


@app.post("/api/matches/{match_id}/ask")
async def ask_match(match_id: str, body: AskBody):
    q = body.question.strip().lower()
    score = compute_scorecard(match_id)

    if "top scorer" in q or "most runs" in q or "highest scorer" in q:
        tb = score["top_batter"]
        if tb:
            return {"answer": f"{tb['name']} is the top scorer with {tb['runs']} runs."}
        return {"answer": "No runs have been recorded yet in this match."}
    if "wickets" in q or "top bowler" in q:
        tw = score["top_bowler"]
        if tw:
            return {"answer": f"{tw['name']} leads the bowling with {tw['wickets']} wicket(s). Total wickets: {score['wickets']}."}
        return {"answer": f"Total wickets fallen so far: {score['wickets']}."}
    if "score" in q or "run rate" in q or "overs" in q:
        return {"answer": f"Current score is {score['runs']}/{score['wickets']} in {score['overs']} overs (Run rate: {score['run_rate']})."}

    return {"answer": "I can only answer questions using the stored match data (score, overs, run rate, top scorer, and wickets)."}


@app.post("/api/matches/{match_id}/simulate")
async def manual_simulate(match_id: str, user: Dict[str, Any] = Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    ball = await emit_next_ball(match_id)
    return {"status": "simulated", "ball": ball}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket, matchId: str = Query("demo"), since: int = Query(0, ge=0)):
    await ws_manager.connect(matchId, ws)
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT * FROM balls WHERE match_id = ? AND seq > ? ORDER BY seq ASC", (matchId, since))
        missed = cur.fetchall()
        conn.close()
        for r in missed:
            await ws.send_text(
                json.dumps(
                    {
                        "type": "ball",
                        "matchId": r["match_id"],
                        "seq": r["seq"],
                        "innings": r["innings"],
                        "over": r["over_num"],
                        "ball": r["ball_in_over"],
                        "batting_team": r["batting_team"],
                        "batter": r["batter"],
                        "bowler": r["bowler"],
                        "runs": r["runs"],
                        "extra": r["extra"],
                        "is_legal": r["is_legal"],
                        "is_wicket": r["is_wicket"],
                        "event_type": r["event_type"],
                        "commentary": r["commentary"],
                        "created_at": r["created_at"],
                    }
                )
            )
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(matchId, ws)


os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")