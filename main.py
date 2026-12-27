import os
import uuid
import json
import re
import secrets
import httpx
import asyncpg
import hashlib
import math
import urllib.parse
import ssl as sslmod
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import FastAPI, Request, BackgroundTasks, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, JSONResponse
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

def is_junk_memory(content: str):
    if not content: return True
    c = content.lower().strip()
    if c.endswith("?"): return True
    if "?" in c: return True
    bad_phrases = ["kaunsi dawai","konsi davai","kon si dawai","which medicine","specific medicine","specific dawai","should not be given a specific"]
    if any(b in c for b in bad_phrases): return True
    interrogatives = ["kaunsi","konsi","kaun si","kon si","kisse","kise","konsa","kaunsa"," kya ","kab ","kaha","kahan","kaise","kis ","kisko","kiski","kisne","which","what ","when ","where ","who ","whom ","whose ","how "]
    if any(w in c for w in interrogatives): return True
    if "kaun " in c: return True
    if "nahi den" in c and not any(d in c for d in ["penicillin","amoxicillin","ampicillin","aspirin","diabetes","rct","dard","sugar","allergy"]): return True
    if len(c.split()) < 3: return True
    return False

def is_appointment(text: str):
    c = text.lower()
    keys = ["appointment","kal ","tomorrow","baje "," rct ","followup","dobara aana","next visit"," agle ","parso","kab aana"]
    if any(k in c for k in keys): return True
    if re.search(r"\d+\s*(baje|am|pm|:00)", c): return True
    return False

def is_followup_query(text: str):
    c = text.lower()
    keys = ["followup","follow up","pain","dard","review","rct ke baad","checkup","baki hai"]
    return any(k in c for k in keys)

async def get_pool():
    global _pool
    if _pool is not None: return _pool
    dsn = (DATABASE_URL or "").strip().strip('"').strip("'")
    base = dsn.split("?")[0]
    ssl_ctx = None
    try:
        if "supabase" in dsn or "pooler" in dsn:
            ctx = sslmod.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = sslmod.CERT_NONE
            ssl_ctx = ctx
    except Exception as e: print("dsn parse fail", e)
    _pool = await asyncpg.create_pool(base, min_size=1, max_size=5, statement_cache_size=0, ssl=ssl_ctx)
    return _pool

async def get_mem_cols():
    global _mem_cols_cache
    if _mem_cols_cache: return _mem_cols_cache
    pool = await get_pool()
    async with pool.acquire() as con:
        rows = await con.fetch("SELECT column_name FROM information_schema.columns WHERE table_name='memories'")
        _mem_cols_cache = set([r['column_name'] for r in rows])
        return _mem_cols_cache

def get_type_col_from(cols):
    for cand in ["type","memory_type","category","kind"]:
        if cand in cols: return cand
    return None

# ===== AUTH HELPERS =====
async def find_matched_clinic(user_id: str):
    try:
        pool = await get_pool()
        async with pool.acquire() as con:
            rows = await con.fetch("SELECT clinic FROM clinic_keys WHERE active=true")
            clinics = [r["clinic"] for r in rows]
    except:
        clinics = []
    matched = None
    for c in sorted(clinics, key=len, reverse=True):
        if user_id == c or user_id.startswith(c+"_"):
            matched = c
            break
    if matched:
        return matched
    if user_id.endswith("_ramesh"):
        return user_id[:-7]
    if "_" in user_id and not user_id.startswith("wa_"):
        parts = user_id.split("_")
        if len(parts) >= 3:
            return "_".join(parts[:-1])
        elif len(parts)==2:
            return parts[0]
    return None

async def check_clinic_auth(user_id: str, provided_key: Optional[str]):
    if user_id.startswith("wa_"):
        return True, "wa"
    if user_id.startswith("demo_"):
        return True, "demo"
    matched = await find_matched_clinic(user_id)
    if not matched:
        return True, None
    if matched in ("demo","test"):
        return True, matched
    try:
        pool = await get_pool()
        async with pool.acquire() as con:
            row = await con.fetchrow("SELECT api_key, active FROM clinic_keys WHERE clinic=$1", matched)
    except Exception as e:
        print("auth lookup fail", e)
        return True, matched
    if not row or not row["active"]:
        return True, matched
    expected = row["api_key"]
    if not provided_key:
        return False, matched
    if provided_key.strip() == expected.strip():
        return True, matched
    return False, matched

async def check_clinic_auth_direct(clinic: str, provided_key: Optional[str]):
    if clinic in ("demo","test","wa"):
        return True
    try:
        pool = await get_pool()
        async with pool.acquire() as con:
            row = await con.fetchrow("SELECT api_key, active FROM clinic_keys WHERE clinic=$1", clinic)
    except:
        return True
    if not row or not row["active"]:
        return True
    if not provided_key:
        return False
    return provided_key.strip() == row["api_key"].strip()

def get_provided_key(body_key: Optional[str], request: Request):
    if body_key:
        return body_key
    h = request.headers.get("x-api-key")
    if h:
        return h
    q = request.query_params.get("key")
    if q:
        return q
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
            await con.execute("""
            CREATE TABLE IF NOT EXISTS clinic_keys (
              clinic TEXT PRIMARY KEY,
              api_key TEXT NOT NULL,
              active BOOLEAN DEFAULT true,
              created_at TIMESTAMPTZ DEFAULT NOW()
            );""")
            try:
                rows = await con.fetch("SELECT column_name FROM information_schema.columns WHERE table_name='memories'")
                cn = [r['column_name'] for r in rows]
                if 'memory_type' in cn:
                    await con.execute('UPDATE memories SET "type" = memory_type WHERE ("type" IS NULL OR "type"=\'episodic\') AND memory_type IS NOT NULL;')
            except Exception as e: print("migrate fail", e)
        _mem_cols_cache = None
    except Exception as e: print("DB startup fail:", e)

def parse_emb(x):
    if x is None: return None
    if isinstance(x, list): return x
    if isinstance(x, str):
        s = x.strip().strip("[]")
        try: return [float(v) for v in s.split(",") if v.strip()!=""]
        except: return None
    try: return list(x)
    except: return None

def cosine(a,b):
    try:
        dot = sum(x*y for x,y in zip(a,b))
        na = math.sqrt(sum(x*x for x in a))
        nb = math.sqrt(sum(y*y for y in b))
        if na==0 or nb==0: return 0.0
        return dot/(na*nb)
    except: return 0.0

async def get_embedding(text: str):
    text = text.strip()
    if not text: return [0.0]*768
    if GEMINI_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GEMINI_API_KEY}"
            payload = {"content":{"parts":[{"text":text}]},"outputDimensionality":768}
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.post(url, json=payload)
                if r.status_code==200:
                    vals = r.json().get("embedding",{}).get("values",[])
                    if len(vals)==768: return vals
        except Exception as e: print("emb fail:", e)
    h = hashlib.sha256(text.encode()).digest()
    vec = [((h[i % 32]/255.0)-0.5) for i in range(768)]
    n = math.sqrt(sum(x*x for x in vec)) or 1
    return [x/n for x in vec]

_groq_model = None
async def get_groq_model():
    global _groq_model
    if _groq_model: return _groq_model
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
    except Exception as e: print("groq list fail:", e)
    _groq_model = "openai/gpt-oss-20b"
    return _groq_model

async def raw_generate(prompt: str, max_tokens=300):
    if not GROQ_API_KEY: return "LLM key nahi hai. Doctor confirm kare."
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
                if not old_emb: continue
                if cosine(emb, old_emb) > 0.92: return {"skipped":"DUPLICATE"}
    except Exception as e: print("dedup fail", e)
    nid = uuid.uuid4()
    emb_str = "["+",".join(map(str,emb))+"]"
    data = {}
    data["id"] = nid
    data["user_id"] = user_id
    data["content"] = content
    data["embedding"] = emb_str
    if type_col: data[type_col] = mtype
    if "importance" in cols: data["importance"] = imp
    if "status" in cols: data["status"] = "active"
    col_names = list(data.keys())
    vals = [data[c] for c in col_names]
    quoted = [f'"{c}"' for c in col_names]
    ph = []
    for i,c in enumerate(col_names, start=1):
        if c=="embedding": ph.append(f"${i}::vector")
        else: ph.append(f"${i}")
    q = f'INSERT INTO memories ({",".join(quoted)}) VALUES ({",".join(ph)})'
    async with pool.acquire() as con:
        await con.execute(q, *vals)
    return {"id": str(nid)}

async def extract_and_save(user_id: str, text: str):
    if is_junk_memory(text): return {"skipped": "question, save nahi karna"}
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
            if not content or is_junk_memory(content): continue
            mtype=item.get("type","episodic")
            if mtype not in ["core","episodic","preference"]: mtype="episodic"
            imp=float(item.get("importance",0.7))
            if force_appt:
                mtype="episodic"
                imp=0.95
                if not content.lower().startswith("appointment"):
                    content="Appointment: "+content
            emb=await get_embedding(content)
            await decide_conflict_and_save(user_id,content,mtype,imp,emb)
            saved+=1
        except Exception as e: print("save fail",e)
    if force_appt and saved==0:
        try:
            c = text.strip()
            if not c.lower().startswith("appointment"): c = "Appointment: " + c
            emb=await get_embedding(c)
            await decide_conflict_and_save(user_id,c,"episodic",0.95,emb)
            saved=1
        except Exception as e: print("appt fallback fail", e)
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
    is_follow_q = is_followup_query(query)
    results=[]
    now=datetime.now(timezone.utc)
    for rr in rows_raw:
        d = dict(rr)
        content = d.get("content") or ""
        if not content or is_junk_memory(content): continue
        if d.get("status") not in (None,"active"):
            if d.get("status") != "active": continue
        emb_str = d.get("emb_text") or d.get("embedding")
        emb = parse_emb(emb_str)
        if not emb: continue
        try: sim=float(cosine(qemb,emb))
        except: sim=0.0
        try: imp=float(d.get("importance") or 0.5)
        except: imp=0.5
        rtype = d.get("type") or d.get("memory_type") or d.get("category") or "episodic"
        try:
            created=d.get("created_at")
            if created is None: recency=0.5
            else:
                if created.tzinfo is None: created=created.replace(tzinfo=timezone.utc)
                days=(now-created).total_seconds()/86400
                recency=1.0/(1.0+days/7.0)
                if recency<0.1: recency=0.1
        except: recency=0.5
        base=sim*(0.7+0.3*imp)
        final=0.8*base+0.2*recency
        if is_last and rtype=="episodic": final=final*1.4
        clow = content.lower()
        if is_dawai_q and ("penicillin" in clow or "allergy" in clow): final=final*1.5
        if is_appt_q and ("appointment" in clow or "kal" in clow or "baje" in clow): final=final*1.5
        if is_follow_q and ("rct" in clow or "dard" in clow or "pain" in clow or "appointment" in clow): final=final*1.5
        results.append({"id":str(d.get("id")),"content":content,"type":rtype,"importance":imp,"similarity":round(sim,3),"final_score":round(final,3),"_final":final})
    results.sort(key=lambda x: x["_final"], reverse=True)
    for x in results: x.pop("_final",None)
    return results[:top_k]

def answer_with_memory(user_id, query, memories):
    clean=[m for m in memories if not is_junk_memory(m.get("content",""))]
    if not clean: return None
    qlow = query.lower()
    is_dawai_q = any(w in qlow for w in ["dawai","davai","dava","dawa","medicine","deni","dene"])
    if is_dawai_q:
        allergy = [m for m in clean if "penicillin" in m["content"].lower() or "allergy" in m["content"].lower()]
        if allergy:
            others = [m for m in clean if m not in allergy]
            clean = allergy + others
            return clean
    is_appt_q = any(w in qlow for w in ["appointment","kal ","kab aana","next visit","followup"])
    if is_appt_q:
        appts = [m for m in clean if "appointment" in m["content"].lower()]
        if appts:
            others = [m for m in clean if m not in appts]
            return appts + others
    if is_followup_query(query):
        foll = [m for m in clean if any(k in m["content"].lower() for k in ["rct","dard","pain","appointment"])]
        if foll:
            others = [m for m in clean if m not in foll]
            return foll + others
    try:
        max_sim = max(float(m.get("similarity",0)) for m in clean)
        if max_sim < 0.35: return None
    except: pass
    return clean

async def build_answer(user_id, query, memories):
    clean=answer_with_memory(user_id,query,memories)
    if not clean:
        return "Is patient ka record mere paas nahi hai. Doctor confirm kare. [For Doctor Use Only]"
    qlow = query.lower()
    is_dawai_q = any(w in qlow for w in ["dawai","davai","dava","dawa","medicine","deni","dene"])
    is_last = ("last" in qlow or "pichli" in qlow or "pichla" in qlow)
    is_appt_q = any(w in qlow for w in ["appointment","kal ","kab aana","next visit","followup","kal aana"])
    is_follow_q = is_followup_query(query)
    if is_dawai_q:
        for m in clean:
            if "penicillin" in m["content"].lower():
                return f"WARN: {m['content']}. Ye dawai nahi deni chahiye. Doctor confirm kare. [For Doctor Use Only]"
    if is_appt_q and not is_follow_q:
        for m in clean:
            if "appointment" in m["content"].lower():
                return f"{m['content']}. Doctor confirm kare. [For Doctor Use Only]"
    if is_follow_q:
        for m in clean:
            cl = m["content"].lower()
            if "rct" in cl or "dard" in cl or "pain" in cl:
                return f"Followup: {m['content']}. 3 din baad pain check karo. Doctor confirm kare. [For Doctor Use Only]"
        if clean:
            return f"Followup: {clean[0]['content']}. 3 din baad pain check karo. Doctor confirm kare. [For Doctor Use Only]"
    if is_last:
        epis = [m for m in clean if m.get("type")=="episodic"]
        if epis:
            return f"Last time: {epis[0]['content']}. Doctor confirm kare. [For Doctor Use Only]"
    prompt=f"""Sirf in memories se jawab do, naya dawai ka naam invent mat karo:
{clean}
Rules:
1. Allergy match ho to pehli line WARN se start karo
2. Koi alternative dawai suggest mat karo
3. Short Hinglish, 60 words se kam
4. Last me likho: Doctor confirm kare. [For Doctor Use Only]
5. Hinglish as-is, translate mat karo
Sawaal: {query}"""
    ans=await raw_generate(prompt,250)
    if "Doctor confirm kare" not in ans:
        ans=ans.strip()+" Doctor confirm kare. [For Doctor Use Only]"
    return ans

class AddIn(BaseModel):
    user_id: str
    content: str
    type: str = "episodic"
    importance: float = 0.7
    api_key: Optional[str] = None
class SearchIn(BaseModel):
    user_id: str
    query: str
    top_k: int = 3
    api_key: Optional[str] = None
class ChatIn(BaseModel):
    user_id: str
    message: str
    api_key: Optional[str] = None
class RegisterIn(BaseModel):
    clinic: str

@app.get("/")
async def root(): return {"ok":True,"service":"Memory Layer V6 prod"}
@app.get("/health")
async def health(): return {"status":"V6 prod running"}
@app.get("/debug/env")
async def debug_env():
    return {"has_DATABASE_URL":bool(DATABASE_URL),"has_GEMINI":bool(GEMINI_API_KEY),"has_GROQ":bool(GROQ_API_KEY),"db_start":(DATABASE_URL[:30] if DATABASE_URL else "empty")}
@app.get("/debug/db")
async def debug_db():
    try:
        pool=await get_pool()
        async with pool.acquire() as con:
            c=await con.fetchval("SELECT COUNT(*) FROM memories")
            return {"ok":True,"count":int(c)}
    except Exception as e: return {"ok":False,"err":str(e)}
@app.get("/debug/schema")
async def debug_schema():
    try:
        cols=await get_mem_cols()
        return {"columns": sorted(list(cols)), "type_col": get_type_col_from(cols)}
    except Exception as e: return {"error":str(e)}
@app.get("/debug/emb")
async def debug_emb():
    v=await get_embedding("test hello")
    return {"ok":True,"len":len(v)}
@app.get("/debug/llm")
async def debug_llm():
    m=await get_groq_model()
    a=await raw_generate("1 line me hello bolo",50)
    return {"ok":True,"model":m,"answer":a}

@app.post("/v1/clinic/register")
async def clinic_register(d: RegisterIn):
    clinic = (d.clinic or "").strip()
    if not clinic:
        return {"ok":False,"error":"clinic required"}
    if not re.match(r"^[A-Za-z0-9_-]+$", clinic):
        return {"ok":False,"error":"clinic me sirf a-z 0-9 _ - allowed"}
    if clinic.startswith("wa_"):
        return {"ok":False,"error":"wa_ reserved hai"}
    pool = await get_pool()
    async with pool.acquire() as con:
        row = await con.fetchrow("SELECT api_key FROM clinic_keys WHERE clinic=$1", clinic)
        if row:
            return {"clinic":clinic,"api_key":row["api_key"],"demo_link":f"/demo?clinic={clinic}&key={row['api_key']}"}
        new_key = secrets.token_urlsafe(24)
        await con.execute("INSERT INTO clinic_keys (clinic, api_key, active) VALUES ($1,$2,true) ON CONFLICT (clinic) DO NOTHING", clinic, new_key)
        row2 = await con.fetchrow("SELECT api_key FROM clinic_keys WHERE clinic=$1", clinic)
        final_key = row2["api_key"] if row2 else new_key
        return {"clinic":clinic,"api_key":final_key,"demo_link":f"/demo?clinic={clinic}&key={final_key}"}

@app.get("/v1/clinic/check")
async def clinic_check(clinic: str = Query("demo"), key: str = Query("", alias="key")):
    ok = await check_clinic_auth_direct(clinic, key)
    return {"clinic":clinic,"ok":ok}

@app.post("/v1/memory/add")
async def memory_add(d: AddIn, request: Request):
    pk = get_provided_key(d.api_key, request)
    ok,_ = await check_clinic_auth(d.user_id, pk)
    if not ok:
        return JSONResponse(status_code=401, content={"error":"Invalid clinic key"})
    if is_junk_memory(d.content): return {"skipped":"junk, sawaal save nahi hota"}
    emb=await get_embedding(d.content)
    return await decide_conflict_and_save(d.user_id,d.content.strip(),d.type,d.importance,emb)

@app.post("/v1/memory/search")
async def memory_search(d: SearchIn, request: Request):
    try:
        pk = get_provided_key(d.api_key, request)
        ok,_ = await check_clinic_auth(d.user_id, pk)
        if not ok:
            return JSONResponse(status_code=401, content={"query":d.query,"results":[],"error":"Invalid clinic key"})
        res=await search_memories(d.user_id,d.query,d.top_k)
        return {"query":d.query,"results":res}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"query":d.query,"results":[],"error":str(e)}

@app.post("/v1/chat")
async def chat(d: ChatIn, background: BackgroundTasks, request: Request):
    try:
        pk = get_provided_key(d.api_key, request)
        ok,cm = await check_clinic_auth(d.user_id, pk)
        if not ok:
            return {"answer":f"Invalid clinic key for {cm}. Doctor confirm kare. [For Doctor Use Only]","model":"auth","memories_used":0}
        mems=await search_memories(d.user_id,d.message,5)
        ans=await build_answer(d.user_id,d.message,mems)
        background.add_task(extract_and_save,d.user_id,d.message)
        try: m=await get_groq_model()
        except: m="unknown"
        return {"answer":ans,"model":m,"memories_used":len(mems)}
    except Exception as e:
        print("chat fail:",str(e))
        return {"answer":"Server me dikkat hai. Doctor confirm kare. [For Doctor Use Only]","model":"error","memories_used":0}

@app.get("/v1/appointments/list")
async def appointments_list(clinic: str = Query("demo"), key: str = Query("", alias="key")):
    try:
        ok = await check_clinic_auth_direct(clinic, key)
        if not ok:
            return JSONResponse(status_code=401, content={"clinic":clinic,"count":0,"appointments":[],"error":"Invalid clinic key"})
        pool=await get_pool()
        prefix=f"{clinic}_%"
        async with pool.acquire() as con:
            try:
                rows=await con.fetch("SELECT user_id, content, created_at FROM memories WHERE user_id LIKE $1 AND content ILIKE '%appointment%' AND status='active' ORDER BY created_at DESC LIMIT 20", prefix)
            except:
                rows=await con.fetch("SELECT user_id, content, created_at FROM memories WHERE user_id LIKE $1 AND content ILIKE '%appointment%' ORDER BY created_at DESC LIMIT 20", prefix)
            out=[{"patient":r["user_id"],"appointment":r["content"],"created":str(r["created_at"])} for r in rows]
            return {"clinic":clinic,"count":len(out),"appointments":out}
    except Exception as e:
        return {"clinic":clinic,"count":0,"appointments":[],"error":str(e)}

@app.get("/v1/followups/list")
async def followups_list(clinic: str = Query("demo"), key: str = Query("", alias="key")):
    try:
        ok = await check_clinic_auth_direct(clinic, key)
        if not ok:
            return JSONResponse(status_code=401, content={"clinic":clinic,"count":0,"followups":[],"error":"Invalid clinic key"})
        pool=await get_pool()
        prefix=f"{clinic}_%"
        async with pool.acquire() as con:
            try:
                rows=await con.fetch("SELECT user_id, content, created_at FROM memories WHERE user_id LIKE $1 AND (content ILIKE '%rct%' OR content ILIKE '%dard%' OR content ILIKE '%pain%' OR content ILIKE '%appointment%') AND status='active' ORDER BY created_at DESC LIMIT 20", prefix)
            except:
                rows=await con.fetch("SELECT user_id, content, created_at FROM memories WHERE user_id LIKE $1 AND (content ILIKE '%rct%' OR content ILIKE '%dard%') ORDER BY created_at DESC LIMIT 20", prefix)
            out=[{"patient":r["user_id"],"followup":r["content"]+" | 3 din baad pain check karo","created":str(r["created_at"])} for r in rows]
            return {"clinic":clinic,"count":len(out),"followups":out}
    except Exception as e:
        return {"clinic":clinic,"count":0,"followups":[],"error":str(e)}

@app.post("/v1/maintenance/backfill")
async def backfill():
    pool=await get_pool()
    async with pool.acquire() as con:
        rows=await con.fetch("SELECT id,content FROM memories WHERE embedding IS NULL LIMIT 20")
        fixed=0
        for r in rows:
            emb=await get_embedding(r["content"])
            await con.execute("UPDATE memories SET embedding=$1::vector WHERE id=$2","["+",".join(map(str,emb))+"]",r["id"])
            fixed+=1
        return {"fixed":fixed}

@app.post("/v1/maintenance/run")
async def maintenance():
    try:
        pool=await get_pool()
        cols=await get_mem_cols()
        type_col = get_type_col_from(cols) or "type"
        if "status" not in cols: return {"ok":False,"error":"status column nahi hai"}
        async with pool.acquire() as con:
            d=await con.execute(f'UPDATE memories SET status=\'forgotten\' WHERE "{type_col}"=\'episodic\' AND importance<0.4 AND created_at < NOW() - INTERVAL \'30 days\' AND status=\'active\'')
            return {"ok":True,"result":d}
    except Exception as e: return {"ok":False,"error":str(e)}

@app.get("/demo", response_class=HTMLResponse)
async def demo(clinic: str = Query("demo"), t: str = Query(""), key: str = Query("")):
    if os.path.exists("chat.html"):
        try:
            with open("chat.html","r",encoding="utf-8") as f:
                return HTMLResponse(f.read())
        except Exception as e: print("demo read fail",e)
    return HTMLResponse("<h3>chat.html missing hai</h3><p>For Doctor Use Only</p>")

@app.get("/webhook/whatsapp")
async def wa_verify(hub_mode: str = Query("", alias="hub.mode"), hub_challenge: str = Query("", alias="hub.challenge"), hub_verify_token: str = Query("", alias="hub.verify_token")):
    if hub_verify_token==WHATSAPP_VERIFY_TOKEN: return PlainTextResponse(hub_challenge)
    return PlainTextResponse("fail",status_code=403)

@app.post("/webhook/whatsapp")
async def wa_incoming(req: Request, background: BackgroundTasks):
    try:
        data=await req.json()
        for entry in data.get("entry",[]):
            for ch in entry.get("changes",[]):
                val=ch.get("value",{})
                for msg in val.get("messages",[]):
                    from_no=msg.get("from","")
                    txt=msg.get("text",{}).get("body","")
                    if txt:
                        uid=f"wa_{from_no}"
                        mems=await search_memories(uid,txt,5)
                        ans=await build_answer(uid,txt,mems)
                        background.add_task(extract_and_save,uid,txt)
                        if WHATSAPP_TOKEN and WHATSAPP_PHONE_ID:
                            try:
                                async with httpx.AsyncClient(timeout=15) as client:
                                    await client.post(f"https://graph.facebook.com/v19.0/{WHATSAPP_PHONE_ID}/messages",
                                        headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
                                        json={"messaging_product":"whatsapp","to":from_no,"text":{"body":ans[:900]}})
                            except Exception as e: print("WA send fail",e)
        return {"ok":True}
    except Exception as e:
        print("WA err",e)
        return {"ok":True}
