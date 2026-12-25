import os
import uuid
import json
import re
import httpx
import asyncpg
import hashlib
import math
import urllib.parse
import ssl as sslmod
from datetime import datetime, timezone
from typing import List
from fastapi import FastAPI, Request, BackgroundTasks, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "").strip().strip('"').strip("'")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN", "test123")
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", "")
WHATSAPP_PHONE_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")

app = FastAPI(title="Memory Layer V6 prod")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_pool = None
_mem_cols_cache = None

# ===== JUNK FILTER V3 =====
def is_junk_memory(content: str):
    if not content:
        return True
    c = content.lower().strip()
    if c.endswith("?"):
        return True
    if "?" in c:
        return True
    bad_phrases = ["kaunsi dawai","konsi davai","kon si dawai","which medicine","specific medicine","specific dawai","should not be given a specific"]
    if any(b in c for b in bad_phrases):
        return True
    interrogatives = ["kaunsi","konsi","kaun si","kon si","kisse","kise","konsa","kaunsa"," kya ","kab ","kaha","kahan","kaise","kis ","kisko","kiski","kisne","which","what ","when ","where ","who ","whom ","whose ","how "]
    if any(w in c for w in interrogatives):
        return True
    if "kaun " in c:
        return True
    if "nahi den" in c and not any(d in c for d in ["penicillin","amoxicillin","ampicillin","aspirin","diabetes","rct","dard","sugar","allergy"]):
        return True
    if len(c.split()) < 3:
        return True
    return False

# ===== HAATH-1 : appointment detector =====
def is_appointment(text: str):
    c = text.lower()
    keys = ["appointment","kal ","tomorrow","baje "," rct ","followup","dobara aana","next visit"," agle ","parso","kab aana"]
    if any(k in c for k in keys):
        return True
    if re.search(r"\d+\s*(baje|am|pm|:00)", c):
        return True
    return False

async def get_pool():
    global _pool
    if _pool is not None:
        return _pool
    dsn = (DATABASE_URL or "").strip().strip('"').strip("'")
    base = dsn.split("?")[0]
    ssl_ctx = None
    try:
        if "supabase" in dsn or "pooler" in dsn:
            ctx = sslmod.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = sslmod.CERT_NONE
            ssl_ctx = ctx
    except Exception as e:
        print("dsn parse fail", e)
    _pool = await asyncpg.create_pool(base, min_size=1, max_size=5, statement_cache_size=0, ssl=ssl_ctx)
    return _pool

async def get_mem_cols():
    global _mem_cols_cache
    if _mem_cols_cache:
        return _mem_cols_cache
    pool = await get_pool()
    async with pool.acquire() as con:
        rows = await con.fetch("SELECT column_name FROM information_schema.columns WHERE table_name='memories'")
        _mem_cols_cache = set([r['column_name'] for r in rows])
        return _mem_cols_cache

def get_type_col_from(cols):
    for cand in ["type","memory_type","category","kind"]:
        if cand in cols:
            return cand
    return None

@app.on_event("startup")
async def startup():
    global _mem_cols_cache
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
            );""")
            await con.execute('ALTER TABLE memories ADD COLUMN IF NOT EXISTS "type" TEXT DEFAULT \'episodic\';')
            await con.execute('ALTER TABLE memories ADD COLUMN IF NOT EXISTS importance FLOAT DEFAULT 0.5;')
            await con.execute('ALTER TABLE memories ADD COLUMN IF NOT EXISTS status TEXT DEFAULT \'active\';')
            try:
                rows = await con.fetch("SELECT column_name FROM information_schema.columns WHERE table_name='memories'")
                cn = [r['column_name'] for r in rows]
                if 'memory_type' in cn:
                    await con.execute('UPDATE memories SET "type" = memory_type WHERE ("type" IS NULL OR "type"=\'episodic\') AND memory_type IS NOT NULL;')
            except Exception as e:
                print("migrate fail", e)
        _mem_cols_cache = None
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

def cosine(a,b):
    try:
        dot = sum(x*y for x,y in zip(a,b))
        na = math.sqrt(sum(x*x for x in a))
        nb = math.sqrt(sum(y*y for y in b))
        if na==0 or nb==0:
            return 0.0
        return dot/(na*nb)
    except:
        return 0.0

async def get_embedding(text: str):
    text = text.strip()
    if not text:
        return [0.0]*768
    if GEMINI_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GEMINI_API_KEY}"
            payload = {"content":{"parts":[{"text":text}]},"outputDimensionality":768}
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.post(url, json=payload)
                if r.status_code==200:
                    vals = r.json().get("embedding",{}).get("values",[])
                    if len(vals)==768:
                        return vals
        except Exception as e:
            print("emb fail:", e)
    h = hashlib.sha256(text.encode()).digest()
    vec = [((h[i % 32]/255.0)-0.5) for i in range(768)]
    n = math.sqrt(sum(x*x for x in vec)) or 1
    return [x/n for x in vec]

_groq_model = None
async def get_groq_model():
    global _groq_model
    if _groq_model:
        return _groq_model
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {GROQ_API_KEY}"})
            if r.status_code==200:
                ids = [m["id"] for m in r.json().get("data",[])]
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
            r = await client.post("https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0.2,"max_tokens":max_tokens})
            if r.status_code==200:
                return r.json()["choices"][0]["message"]["content"].strip()
            else:
                print("groq err", r.text)
                return "Is patient ka record mere paas nahi hai. Doctor confirm kare. [For Doctor Use Only]"
    except Exception as e:
        print("llm fail:", e)
        return "Is patient ka record mere paas nahi hai. Doctor confirm kare. [For Doctor Use Only]"

async def decide_conflict_and_save(user_id: str, content: str, mtype: str, imp: float, emb: List[float]):
    pool = await get_pool()
    cols = await get_mem_cols()
    type_col = get_type_col_from(cols)
    try:
        async with pool.acquire() as con:
            rows = await con.fetch("SELECT id, content, embedding::text as emb FROM memories WHERE user_id=$1 AND embedding IS NOT NULL LIMIT 50", user_id)
            for row in rows:
                old_emb = parse_emb(row["emb"])
                if not old_emb:
                    continue
                if cosine(emb, old_emb) > 0.92:
                    return {"skipped":"DUPLICATE"}
    except Exception as e:
        print("dedup fail", e)
    nid = uuid.uuid4()
    emb_str = "["+",".join(map(str,emb))+"]"
    data = {}
    data["id"] = nid
    data["user_id"] = user_id
    data["content"] = content
    data["embedding"] = emb_str
    if type_col:
        data[type_col] = mtype
    if "importance" in cols:
        data["importance"] = imp
    if "status" in cols:
        data["status"] = "active"
    col_names = list(data.keys())
    vals = [data[c] for c in col_names]
    quoted = [f'"{c}"' for c in col_names]
    ph = []
    for i,c in enumerate(col_names, start=1):
        if c=="embedding":
            ph.append(f"${i}::vector")
        else:
            ph.append(f"${i}")
    q = f'INSERT INTO memories ({",".join(quoted)}) VALUES ({",".join(ph)})'
    async with pool.acquire() as con:
        await con.execute(q, *vals)
    return {"id": str(nid)}

async def extract_and_save(user_id: str, text: str):
    if is_junk_memory(text):
        return {"skipped": "question, save nahi karna"}
    force_appt = is_appointment(text)
    prompt = f"""Tum memory extractor ho. Niche user text se facts nikalo.
STRICT DO NOT TRANSLATE, Hinglish as-is rakho.
Sawaal ko save mat karo (jo ? se end ho usko ignore karo).
Return JSON list: [{{"content":"...","type":"core/episodic/preference","importance":0.9}}]
Text: {text}"""
    try:
        out = await raw_generate(prompt, 400)
        o = out.strip()
        s = o[o.find("["):o.rfind("]")+1] if "[" in o and "]" in o else "[]"
        items = json.loads(s) if s else []
    except:
        items = [{"content":text,"type":"episodic","importance":0.7}]
    saved=0
    for item in items:
        try:
            content=(item.get("content") or "").strip()
            if not content or is_junk_memory(content):
                continue
            mtype=item.get("type","episodic")
            if mtype not in ["core","episodic","preference"]:
                mtype="episodic"
            imp=float(item.get("importance",0.7))
            if force_appt:
                mtype="episodic"
                imp=0.95
                if not content.lower().startswith("appointment"):
                    content="Appointment: "+content
            emb=await get_embedding(content)
            await decide_conflict_and_save(user_id,content,mtype,imp,emb)
            saved+=1
        except Exception as e:
            print("save fail",e)
    # HAATH fallback - LLM ne kuch na diya to raw text save karo
    if force_appt and saved==0:
        try:
            c = text.strip()
            if not c.lower().startswith("appointment"):
                c = "Appointment: " + c
            emb=await get_embedding(c)
            await decide_conflict_and_save(user_id,c,"episodic",0.95,emb)
            saved=1
        except Exception as e:
            print("appt fallback fail", e)
    return {"saved":saved}

async def search_memories(user_id: str, query: str, top_k: int = 5):
    qemb = await get_embedding(query)
    pool = await get_pool()
    async with pool.acquire() as con:
        rows_raw = await con.fetch("SELECT *, embedding::text as emb_text FROM memories WHERE user_id=$1 LIMIT 100", user_id)
    q = query.lower()
    is_last = ("last" in q or "pichli" in q or "pichla" in q or "pichhle" in q)
    is_dawai_q = any(w in q for w in ["dawai","davai","dava","dawa","medicine","deni","dene"])
    is_appt_q = any(w in q for w in ["appointment","kal ","kab aana","next visit","followup","kal aana","appointment kab"])
    results=[]
    now=datetime.now(timezone.utc)
    for rr in rows_raw:
        d = dict(rr)
        content = d.get("content") or ""
        if not content or is_junk_memory(content):
            continue
        if d.get("status") not in (None,"active"):
            if d.get("status") != "active":
                continue
        emb_str = d.get("emb_text") or d.get("embedding")
        emb = parse_emb(emb_str)
        if not emb:
            continue
        try:
            sim=float(cosine(qemb,emb))
        except:
            sim=0.0
        try:
            imp=float(d.get("importance") or 0.5)
        except:
            imp=0.5
        rtype = d.get("type") or d.get("memory_type") or d.get("category") or "episodic"
        try:
            created=d.get("created_at")
            if created is None:
                recency=0.5
            else:
                if created.tzinfo is None:
                    created=created.replace(tzinfo=timezone.utc)
                days=(now-created).total_seconds()/86400
                recency=1.0/(1.0+days/7.0)
                if recency<0.1:
                    recency=0.1
        except:
            recency=0.5
        base=sim*(0.7+0.3*imp)
        final=0.8*base+0.2*recency
        if is_last and rtype=="episodic":
            final=final*1.4
        clow = content.lower()
        if is_dawai_q and ("penicillin" in clow or "allergy" in clow):
            final=final*1.5
        if is_appt_q and ("appointment" in clow or "kal" in clow or "baje" in clow):
            final=final*1.5
        results.append({"id":str(d.get("id")),"content":content,"type":rtype,"importance":imp,"similarity":round(sim,3),"final_score":round(final,3),"_final":final})
    results.sort(key=lambda x: x["_final"], reverse=True)
    for x in results:
        x.pop("_final",None)
    return results[:top_k]

def answer_with_memory(user_id, query, memories):
    clean=[m for m in memories if not is_junk_memory(m.get("content",""))]
    if not clean:
        return None
    qlow = query.lower()
    is_dawai_q = any(w in qlow for w in ["dawai","davai","dava","dawa","medicine","deni","dene"])
    if 
