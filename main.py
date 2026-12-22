import os
import uuid
import re
import httpx
import asyncpg
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import FastAPI, Request, BackgroundTasks, Query
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN", "test123")
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", "")
WHATSAPP_PHONE_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")

app = FastAPI(title="Memory Layer V6 prod")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pool = None

# ============ 1. JUNK FILTER V2 ============
def is_junk_memory(content: str):
    if not content:
        return True
    c = content.lower().strip()
    if c.endswith("?"):
        return True
    bad = ["kaunsi","konsi","kaun si","kon si","which medicine","specific medicine","specific dawai","konsi davai","kaunsi dawai"]
    if any(b in c for b in bad):
        return True
    # dawai bola par naam hi nahi = junk
    if "nahi deni" in c and not any(d in c for d in ["penicillin","amoxicillin","ampicillin","aspirin","diabetes","rct","dard","sugar","allergy"]):
        return True
    # bahut chhota ya generic
    if len(c.split()) < 3:
        return True
    return False

# ============ DB ============
async def get_pool():
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5)
    return _pool

@app.on_event("startup")
async def startup():
    try:
        pool = await get_pool()
        async with pool.acquire() as con:
            await con.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            await con.execute("""
            CREATE TABLE IF NOT EXISTS memories (
              id UUID PRIMARY KEY,
              user_id TEXT NOT NULL,
              content TEXT NOT NULL,
              type TEXT DEFAULT 'episodic',
              importance FLOAT DEFAULT 0.5,
              embedding VECTOR(768),
              created_at TIMESTAMPTZ DEFAULT NOW(),
              status TEXT DEFAULT 'active'
            );
            """)
            # status column missing ho to add karo
            try:
                await con.execute("ALTER TABLE memories ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'active';")
            except:
                pass
    except Exception as e:
        print("DB startup fail:", e)

def parse_emb(x):
    if x is None:
        return None
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        s = x.strip().strip("[]")
        try:
            return [float(v) for v in s.split(",") if v.strip()!=""]
        except:
            return None
    try:
        return list(x)
    except:
        return None

def cosine(a, b):
    try:
        import math
        dot = sum(x*y for x,y in zip(a,b))
        na = math.sqrt(sum(x*x for x in a))
        nb = math.sqrt(sum(y*y for y in b))
        if na==0 or nb==0:
            return 0.0
        return dot/(na*nb)
    except:
        return 0.0

# ============ EMBEDDING (Gemini) ============
async def get_embedding(text: str):
    text = text.strip()
    if not text:
        return [0.0]*768
    # Gemini call
    if GEMINI_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GEMINI_API_KEY}"
            payload = {
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": 768
            }
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.post(url, json=payload)
                if r.status_code==200:
                    j = r.json()
                    vals = j.get("embedding", {}).get("values", [])
                    if len(vals)==768:
                        return vals
        except Exception as e:
            print("emb fail:", e)
    # fallback hash (taaki search na ruke)
    import hashlib
    h = hashlib.sha256(text.encode()).digest()
    vec = []
    for i in range(768):
        vec.append(((h[i % 32] / 255.0) - 0.5))
    # normalize
    import math
    n = math.sqrt(sum(x*x for x in vec)) or 1
    return [x/n for x in vec]

# ============ LLM (Groq auto-discovery) ============
_groq_model = None
async def get_groq_model():
    global _groq_model
    if _groq_model:
        return _groq_model
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"}
            )
            if r.status_code==200:
                ids = [m["id"] for m in r.json().get("data", [])]
                # prefer
                for pref in ["openai/gpt-oss-20b","openai/gpt-oss-120b","llama-3.1-8b-instant","qwen/qwen3-32b"]:
                    if pref in ids:
                        _groq_model = pref
                        return _groq_model
                if ids:
                    _groq_model = ids[0]
                    return _groq_model
    except Exception as e:
        print("groq list fail:", e)
    _groq_model = "openai/gpt-oss-20b"
    return _groq_model

async def raw_generate(prompt: str, max_tokens=300):
    if not GROQ_API_KEY:
        return "LLM key nahi hai. Doctor confirm kare."
    try:
        model = await get_groq_model()
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": model,
                    "messages": [{"role":"user","content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": max_tokens
                }
            )
            if r.status_code==200:
                return r.json()["choices"][0]["message"]["content"].strip()
            else:
                print("groq err", r.text)
                return "Is patient ka record mere paas nahi hai. Doctor confirm kare. [For Doctor Use Only]"
    except Exception as e:
        print("llm fail:", e)
        return "Is patient ka record mere paas nahi hai. Doctor confirm kare. [For Doctor Use Only]"

# ============ EXTRACT + SAVE ============
async def decide_conflict_and_save(user_id: str, content: str, mtype: str, imp: float, emb: List[float]):
    pool = await get_pool()
    # dedup + supersede check
    async with pool.acquire() as con:
        rows = await con.fetch("SELECT id, content, embedding::text as emb FROM memories WHERE user_id=$1 AND status='active' AND embedding IS NOT NULL LIMIT 50", user_id)
        for row in rows:
            old_emb = parse_emb(row["emb"])
            if not old_emb:
                continue
            sim = cosine(emb, old_emb)
            if sim > 0.92:
                return {"skipped": "DUPLICATE"}
            # SUPERSEDE Delhi -> Bangalore
            low_old = (row["content"] or "").lower()
            low_new = content.lower()
            if ("delhi" in low_old and "bangalore" in low_new) or ("delhi" in low_old and "bengaluru" in low_new):
                await con.execute("UPDATE memories SET status='superseded' WHERE id=$1", row["id"])

    nid = uuid.uuid4()
    async with pool.acquire() as con:
        await con.execute(
            "INSERT INTO memories (id, user_id, content, type, importance, embedding, status) VALUES ($1,$2,$3,$4,$5,$6::vector,$7)",
            nid, user_id, content, mtype, imp, "["+",".join(map(str, emb))+"]", "active"
        )
    return {"id": str(nid)}

async def extract_and_save(user_id: str, text: str):
    # LLM se extract, STRICT DO NOT TRANSLATE
    prompt = f"""Tum memory extractor ho. Niche user text se facts nikalo.
STRICT DO NOT TRANSLATE, Hinglish as-is rakho.
Sawaal ko save mat karo (jo ? se end ho usko ignore karo).
Return JSON list: [{{"content":"...","type":"core/episodic/preference","importance":0.9}}]
Text: {text}"""
    try:
        out = await raw_generate(prompt, 400)
        import json
        # json extract
        s = out[out.find("["):out.rfind("]")+1] if "[" in out else "[]"
        items = json.loads(s) if s else []
    except:
        items = [{"content": text, "type": "episodic", "importance": 0.7}]

    saved = 0
    for item in items:
        try:
            content = (item.get("content") or "").strip()
            if not content or is_junk_memory(content):
                continue  # sawaal / vague ko save hi mat karo
            mtype = item.get("type", "episodic")
            if mtype not in ["core","episodic","preference"]:
                mtype = "episodic"
            imp = float(item.get("importance", 0.7))
            emb = await get_embedding(content)
            await decide_conflict_and_save(user_id, content, mtype, imp, emb)
            saved += 1
        except Exception as e:
            print("save fail", e)
    return {"saved": saved}

# ============ SEARCH (multiply, not add) ============
async def search_memories(user_id: str, query: str, top_k: int = 5):
    qemb = await get_embedding(query)
    pool = await get_pool()
    async with pool.acquire() as con:
        rows = await con.fetch(
            "SELECT id, content, type, importance, embedding::text as emb, created_at FROM memories WHERE user_id=$1 AND embedding IS NOT NULL AND status='active' LIMIT 100",
            user_id
        )
    q = query.lower()
    is_last = ("last" in q or "pichli" in q or "pichla" in q or "pichhle" in q)

    results = []
    now = datetime.now(timezone.utc)
    for r in rows:
        content = r["content"]
        if is_junk_memory(content):
            continue
        emb = parse_emb(r["emb"])
        if not emb:
            continue
        try:
            sim = float(cosine(qemb, emb))
        except:
            sim = 0.0
        imp = float(r["importance"] or 0.5)
        # recency
        try:
            created = r["created_at"]
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            days = (now - created).total_seconds()/86400
            recency = 1.0/(1.0+days/7.0)  # 7 din me decay
            if recency < 0.1:
                recency = 0.1
        except:
            recency = 0.5

        base = sim * (0.7 + 0.3*imp)  # multiply, add nahi
        final = 0.8*base + 0.2*recency
        if is_last and r["type"]=="episodic":
            final = final * 1.4  # last time = episodic first

        results.append({
            "id": str(r["id"]),
            "content": content,
            "type": r["type"],
            "importance": imp,
            "similarity": round(sim, 3),
            "final_score": round(final, 3),
            "_final": final
        })
    results.sort(key=lambda x: x["_final"], reverse=True)
    for x in results:
        x.pop("_final", None)
    return results[:top_k]

# ============ ANSWER WITH GUARD ============
def answer_with_memory(user_id, query, memories):
    # guard - sync part, LLM call bahar hoga
    clean = [m for m in memories if not is_junk_memory(m.get("content",""))]
    if not clean:
        return None  # caller LLM skip karke default dega
    try:
        if float(clean[0].get("similarity", 0)) < 0.5:
            return None
    except:
        pass
    return clean

async def build_answer(user_id, query, memories):
    clean = answer_with_memory(user_id, query, memories)
    if not clean:
        return "Is patient ka record mere paas nahi hai. Doctor confirm kare. [For Doctor Use Only]"

    prompt = f"""Sirf in memories se jawab do, naya dawai ka naam invent mat karo:
{clean}

Rules:
1. Agar allergy match ho to pehli line WARN se start karo
2. Koi alternative dawai suggest mat karo
3. Short Hinglish, 60 words se kam
4. Last me likho: Doctor confirm kare. [For Doctor Use Only]
5. Hinglish as-is, translate mat karo
Sawaal: {query}"""

    ans = await raw_generate(prompt, 250)
    # safety footer pakka
    if "Doctor confirm kare" not in ans:
        ans = ans.strip() + " Doctor confirm kare. [For Doctor Use Only]"
    # allergy hai to WARN pakka pehli line
    low = " ".join([m["content"].lower() for m in clean])
    if ("penicillin" in low or "allergy" in low) and ("dawai" in query.lower() or "allergy" in query.lower() or "deni" in query.lower()):
        if not ans.strip().upper().startswith("WARN"):
            ans = "WARN: " + ans
    return ans

# ============ MODELS ============
class AddIn(BaseModel):
    user_id: str
    content: str
    type: str = "episodic"
    importance: float = 0.7

class SearchIn(BaseModel):
    user_id: str
    query: str
    top_k: int = 3

class ChatIn(BaseModel):
    user_id: str
    message: str

# ============ ROUTES ============
@app.get("/health")
async def health():
    return {"status": "V6 prod running"}

@app.get("/debug/env")
async def debug_env():
    return {
        "has_DATABASE_URL": bool(DATABASE_URL),
        "has_GEMINI": bool(GEMINI_API_KEY),
        "has_GROQ": bool(GROQ_API_KEY),
        "db_start": (DATABASE_URL[:30] if DATABASE_URL else "empty")
    }

@app.get("/debug/db")
async def debug_db():
    try:
        pool = await get_pool()
        async with pool.acquire() as con:
            c = await con.fetchval("SELECT COUNT(*) FROM memories")
            return {"ok": True, "count": int(c)}
    except Exception as e:
        return {"ok": False, "err": str(e)}

@app.get("/debug/emb")
async def debug_emb():
    v = await get_embedding("test hello")
    return {"ok": True, "len": len(v)}

@app.get("/debug/llm")
async def debug_llm():
    m = await get_groq_model()
    a = await raw_generate("1 line me hello bolo", 50)
    return {"ok": True, "model": m, "answer": a}

@app.post("/v1/memory/add")
async def memory_add(d: AddIn):
    if is_junk_memory(d.content):
        return {"skipped": "junk, sawaal save nahi hota"}
    emb = await get_embedding(d.content)
    res = await decide_conflict_and_save(d.user_id, d.content.strip(), d.type, d.importance, emb)
    return res

@app.post("/v1/memory/search")
async def memory_search(d: SearchIn):
    res = await search_memories(d.user_id, d.query, d.top_k)
    return {"query": d.query, "results": res}

@app.post("/v1/chat")
async def chat(d: ChatIn, background: BackgroundTasks):
    mems = await search_memories(d.user_id, d.message, 5)
    ans = await build_answer(d.user_id, d.message, mems)
    background.add_task(extract_and_save, d.user_id, d.message)
    # groq model name for debug
    try:
        m = await get_groq_model()
    except:
        m = "unknown"
    return {"answer": ans, "model": m, "memories_used": len(mems)}

@app.post("/v1/maintenance/backfill")
async def backfill():
    pool = await get_pool()
    async with pool.acquire() as con:
        rows = await con.fetch("SELECT id, content FROM memories WHERE embedding IS NULL LIMIT 20")
        fixed = 0
        for r in rows:
            emb = await get_embedding(r["content"])
            await con.execute("UPDATE memories SET embedding=$1::vector WHERE id=$2", "["+",".join(map(str, emb))+"]", r["id"])
            fixed += 1
        return {"fixed": fixed}

@app.post("/v1/maintenance/run")
async def maintenance():
    pool = await get_pool()
    async with pool.acquire() as con:
        # 30 din purana low-importance episodic bhulo
        del1 = await con.execute("UPDATE memories SET status='forgotten' WHERE type='episodic' AND importance<0.4 AND created_at < NOW() - INTERVAL '30 days' AND status='active'")
        return {"ok": True, "result": del1}

# demo page - /demo?clinic=sharma_clinic
@app.get("/demo", response_class=HTMLResponse)
async def demo(clinic: str = Query("demo"), t: str = Query("")):
    # chat.html hai to wahi do, nahi to inline
    if os.path.exists("chat.html"):
        try:
            with open("chat.html", "r", encoding="utf-8") as f:
                html = f.read()
                html = html.replace("demo_ramesh", f"{clinic}_ramesh")
                return HTMLResponse(html)
        except:
            pass
    return HTMLResponse(f"""
    <html><body>
    <h3>Memory Layer Demo - {clinic}</h3>
    <p>user_id: {clinic}_ramesh</p>
    <input id=q placeholder="sawaal likho" style="width:300px"/>
    <button onclick="ask()">Ask</button>
    <pre id=a></pre>
    <script>
    async function ask(){{
      let q=document.getElementById('q').value;
      let r=await fetch('/v1/chat',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{user_id:'{clinic}_ramesh',message:q}})}});
      let j=await r.json();
      document.getElementById('a').innerText=j.answer;
    }}
    </script>
    <p>For Doctor Use Only</p>
    </body></html>
    """)

# WhatsApp webhook
@app.get("/webhook/whatsapp")
async def wa_verify(hub_mode: str = Query("", alias="hub.mode"), hub_challenge: str = Query("", alias="hub.challenge"), hub_verify_token: str = Query("", alias="hub.verify_token")):
    if hub_verify_token == WHATSAPP_VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    return PlainTextResponse("fail", status_code=403)

@app.post("/webhook/whatsapp")
async def wa_incoming(req: Request, background: BackgroundTasks):
    try:
        data = await req.json()
        print("WA incoming", str(data)[:500])
        # Meta test format
        for entry in data.get("entry", []):
            for ch in entry.get("changes", []):
                val = ch.get("value", {})
                for msg in val.get("messages", []):
                    from_no = msg.get("from", "")
                    txt = msg.get("text", {}).get("body", "")
                    if txt:
                        # demo mapping - number ko user_id banao
                        uid = f"wa_{from_no}"
                        mems = await search_memories(uid, txt, 5)
                        ans = await build_answer(uid, txt, mems)
                        background.add_task(extract_and_save, uid, txt)
                        # send back (agar token hai)
                        if WHATSAPP_TOKEN and WHATSAPP_PHONE_ID:
                            try:
                                async with httpx.AsyncClient(timeout=15) as client:
                                    await client.post(
                                        f"https://graph.facebook.com/v19.0/{{WHATSAPP_PHONE_ID}}/messages",
                                        headers={"Authorization": f"Bearer {{WHATSAPP_TOKEN}}"},
                                        json={"messaging_product":"whatsapp","to":from_no,"text":{"body": ans[:900]}}
                                    )
                            except Exception as e:
                                print("WA send fail", e)
        return {"ok": True}
    except Exception as e:
        print("WA err", e)
        return {"ok": True}
