import os, json, re, traceback, requests
from datetime import datetime, timezone
import psycopg2
from fastapi import FastAPI, HTTPException, Request, Query, Header, BackgroundTasks
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

load_dotenv()
app = FastAPI(title="Memory Layer - V6 Prod")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DATABASE_URL=os.getenv("DATABASE_URL")
client=genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
groq_client=Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None

def get_conn(): return psycopg2.connect(DATABASE_URL)
def get_embedding(text: str):
    text=text.strip().replace("\n"," ")[:2000]
    resp=client.models.embed_content(model="gemini-embedding-001", contents=text, config=types.EmbedContentConfig(output_dimensionality=768))
    return resp.embeddings[0].values

EXTRACTOR_SYSTEM="""You extract future-useful facts from chat.
Ignore hi, hello, ok, thanks, haha, bye.
Focus on: person, family, health, allergy, money, location, business, likes/dislikes.
STRICT: DO NOT TRANSLATE. Keep original words.
Return ONLY JSON array: [{"content":"1 line","memory_type":"core/episodic/preference","importance":0.9}]"""

def get_live_groq_ids():
    if not groq_client: return [], "missing"
    try:
        all_m=list(groq_client.models.list().data)
        ids=[m.id for m in all_m]
        chat_ids=[i for i in ids if not any(x in i.lower() for x in ["whisper","tts","embedding","guard","moderation","transcribe"])]
        chat_ids.sort(key=lambda m: 0 if any(x in m.lower() for x in ["8b","20b","32b","lite","flash","mini"]) else 1)
        return chat_ids, ""
    except Exception as e: return [], str(e)[:300]

def raw_generate(prompt: str):
    g_ids,_=get_live_groq_ids()
    for mid in g_ids[:5]:
        try:
            r=groq_client.chat.completions.create(model=mid, messages=[{"role":"user","content":prompt}], temperature=0.2, max_tokens=600)
            txt=r.choices[0].message.content.strip()
            if txt: return txt, mid, ""
        except: continue
    return "", "", "all groq failed"

def extract_facts(chat: str):
    prompt=EXTRACTOR_SYSTEM+f"\n\nChat:\n{chat}\n\nJSON:"
    raw,model,err=raw_generate(prompt)
    if not raw: return [], {"model":model,"error":err}
    try:
        cleaned=re.sub(r"```json|```","",raw).strip()
        data=json.loads(cleaned[cleaned.find("["):cleaned.rfind("]")+1])
        if isinstance(data,dict): data=[data]
        return data, {"model":model,"error":""}
    except Exception as e2: return [], {"raw":raw,"model":model,"error":str(e2)}

def decide_conflict(new_fact: str, candidates):
    if not candidates: return {"decision":"KEEP","target_ids":[]}
    if candidates[0][2]>0.92: return {"decision":"DUPLICATE","target_ids":[candidates[0][0]]}
    cand_text="\n".join([f"- id:{c[0]} | sim:{c[2]:.2f} | {c[1]}" for c in candidates])
    prompt=f"""You are memory conflict solver.
Old:\n{cand_text}\nNew: {new_fact}
Rules: Same meaning -> DUPLICATE, New updates old -> SUPERSEDE, Else KEEP
Return ONLY JSON: {{"decision":"DUPLICATE/SUPERSEDE/KEEP","target_ids":["id1"]}}"""
    raw,_,_=raw_generate(prompt)
    try:
        cleaned=re.sub(r"```json|```","",raw).strip()
        j=json.loads(cleaned[cleaned.find("{"):cleaned.rfind("}")+1])
        dec=j.get("decision","KEEP").upper()
        if dec not in ["DUPLICATE","SUPERSEDE","KEEP"]: dec="KEEP"
        return {"decision":dec,"target_ids":j.get("target_ids",[])}
    except:
        if candidates[0][2]>0.85: return {"decision":"DUPLICATE","target_ids":[candidates[0][0]]}
        return {"decision":"KEEP","target_ids":[]}

def to_aware(dt):
    if dt is None: return datetime.now(timezone.utc)
    if dt.tzinfo is None: return dt.replace(tzinfo=timezone.utc)
    return dt

def search_internal(user_id: str, query: str, top_k=5):
    q_emb=get_embedding(query); q_str="["+",".join(map(str,q_emb))+"]"
    conn=get_conn(); cur=conn.cursor()
    cur.execute("""SELECT id,content,memory_type,importance,access_count,created_at,last_recalled_at,
    1-(embedding <=> %s::vector) as sim FROM memories
    WHERE user_id=%s AND status='active' AND embedding IS NOT NULL
    ORDER BY embedding <=> %s::vector LIMIT 20""",(q_str,user_id,q_str))
    rows=cur.fetchall(); now=datetime.now(timezone.utc); scored=[]
    for r in rows:
        _id,content,mtype,imp,acc,created,recalled=r[0],r[1],r[2],float(r[3] or 0.5),int(r[4] or 0),r[5],r[6]
        try: sim=float(r[7]) if r[7] is not None else 0.0
        except: sim=0.0
        days_old=max(0,(now-to_aware(recalled or created)).total_seconds()/86400.0)
        recency=1.0/(1.0+days_old/7.0)
        base=sim*(0.7+0.3*imp)
        final=0.8*base+0.2*recency+min(0.05,0.01*acc)
        scored.append({"id":str(_id),"content":content,"type":mtype,"importance":imp,"similarity":round(sim,3),"final_score":round(final,3)})
    scored.sort(key=lambda x: x["final_score"],reverse=True); top=scored[:top_k]
    if top:
        cur.execute("UPDATE memories SET access_count=access_count+1, last_recalled_at=now() WHERE id=ANY(%s::uuid[])",([t["id"] for t in top],)); conn.commit()
    cur.close(); conn.close()
    return top

def process_and_save(user_id: str, chat_text: str):
    facts,_=extract_facts(chat_text)
    if not facts: return {"saved":[]}
    conn=get_conn(); cur=conn.cursor(); saved=[]
    for f in facts:
        content=f.get("content","").strip(); mtype=f.get("memory_type","episodic")
        try: imp=float(f.get("importance",0.5))
        except: imp=0.5
        if not content or imp<0.3 or len(content)<5: continue
        emb=get_embedding(content); emb_str="["+",".join(map(str,emb))+"]"
        cur.execute("""SELECT id, content, 1-(embedding <=> %s::vector) as sim FROM memories
        WHERE user_id=%s AND status='active' AND embedding IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT 3""",(emb_str,user_id,emb_str))
        cands=[(str(r[0]),r[1],float(r[2]) if r[2] is not None else 0) for r in cur.fetchall()]
        dec=decide_conflict(content,cands)
        if dec["decision"]=="DUPLICATE":
            try: cur.execute("UPDATE memories SET access_count=access_count+1 WHERE id=%s",(dec["target_ids"][0],))
            except: pass
            continue
        if dec["decision"]=="SUPERSEDE":
            for tid in dec["target_ids"]:
                try: cur.execute("UPDATE memories SET status='superseded' WHERE id=%s",(tid,))
                except: pass
        cur.execute("INSERT INTO memories (user_id,memory_type,content,embedding,importance) VALUES (%s,%s,%s,%s::vector,%s)",(user_id,mtype,content,emb_str,imp))
        saved.append({"content":content})
    conn.commit(); cur.close(); conn.close()
    return {"saved":saved}

def answer_with_memory(user_msg: str, top):
    mem_text="\n".join([f"- {t['content']}" for t in top]) if top else "(no memory)"
    prompt=f"""You are clinic assistant with memory. For Doctor Use Only, not prescription.
Memory:\n{mem_text}\nRules:
1. If allergy in memory, FIRST line WARN in Hinglish.
2. Alternative dawai suggest MAT karo. Sirf likho 'Doctor confirm kare'.
3. Short Hinglish, under 80 words.
User: {user_msg}\nReply:"""
    txt,model,err=raw_generate(prompt)
    return txt,model,err

def check_key(x_api_key: str = None):
    if not x_api_key: return "demo"
    try:
        conn=get_conn(); cur=conn.cursor()
        cur.execute("SELECT org_id FROM api_keys WHERE key=%s",(x_api_key,))
        r=cur.fetchone(); cur.close(); conn.close()
        if r: return r[0]
    except: pass
    return "demo"

def send_whatsapp(to, text):
    TOKEN=os.getenv("WHATSAPP_TOKEN"); PID=os.getenv("WHATSAPP_PHONE_ID")
    if not TOKEN or not PID or "PASTE" in TOKEN: return False
    import requests as rq
    url=f"https://graph.facebook.com/v22.0/{PID}/messages"
    h={"Authorization":f"Bearer {TOKEN}","Content-Type":"application/json"}
    p={"messaging_product":"whatsapp","to":to,"type":"text","text":{"body":text[:1500]}}
    r=rq.post(url,headers=h,json=p,timeout=15)
    return r.status_code==200

class AddReq(BaseModel): user_id: str; text: str; memory_type: str="episodic"; importance: float=0.5
class AutoAddReq(BaseModel): user_id: str; chat: str
class SearchReq(BaseModel): user_id: str; query: str; top_k: int=5
class ChatReq(BaseModel): user_id: str; message: str
class FbReq(BaseModel): user_id: str; query: str; memory_id: str; label: int

@app.get("/")
def root():
    return {"status": "V6 prod running, open /demo or /docs"}
@app.get("/health")
def health(): return {"status":"V6 prod running"}
@app.get("/debug/env")
def debug_env():
    db = os.getenv("DATABASE_URL") or ""
    return {
        "has_DATABASE_URL": bool(db),
        "has_GEMINI": bool(os.getenv("GEMINI_API_KEY")),
        "has_GROQ": bool(os.getenv("GROQ_API_KEY")),
        "db_start": db[:25]  # password nahi dikhega
    }
@app.get("/debug/db")
def debug_db():
    try:
        conn=get_conn(); cur=conn.cursor()
        cur.execute("SELECT count(*) FROM memories")
        c=cur.fetchone()[0]; cur.close(); conn.close()
        return {"ok": True, "count": c}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"ok": False, "error": str(e)[:1000]}

@app.get("/debug/emb")
def debug_emb(q: str = "test"):
    try:
        emb=get_embedding(q)
        return {"ok": True, "len": len(emb)}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"ok": False, "error": str(e)[:1000]}

@app.get("/debug/llm")
def debug_llm2():
    try:
        from fastapi import Query
        txt,model,err=raw_generate("Say hi in one word")
        if txt: return {"ok": True, "model": model, "text": txt}
        return {"ok": False, "error": err}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"ok": False, "error": str(e)[:1000]}



@app.get("/")
def root():
    return {"status": "V6 prod running, open /demo or /docs"}    

@app.get("/demo", response_class=HTMLResponse)
def demo_page():
    try:
        with open("chat.html",encoding="utf-8") as f: return f.read()
    except: return "<h3>chat.html main.py ke paas rakho</h3>"

@app.post("/v1/memory/add")
def add_memory(req: AddReq, x_api_key: str = Header(None)):
    org=check_key(x_api_key)
    real=req.user_id if req.user_id.startswith(org) else f"{org}_{req.user_id}"
    emb=get_embedding(req.text); emb_str="["+",".join(map(str,emb))+"]"
    conn=get_conn(); cur=conn.cursor()
    cur.execute("INSERT INTO memories (user_id,memory_type,content,embedding,importance) VALUES (%s,%s,%s,%s::vector,%s) RETURNING id",(real,req.memory_type,req.text,emb_str,req.importance))
    nid=str(cur.fetchone()[0]); conn.commit(); cur.close(); conn.close()
    return {"status":"saved","id":nid,"real_user":real}

@app.post("/v1/memory/search")
def search_memory(req: SearchReq, x_api_key: str = Header(None)):
    try:
        org=check_key(x_api_key)
        real=req.user_id if req.user_id.startswith(org) else f"{org}_{req.user_id}"
        return {"query":req.query,"results":search_internal(real,req.query,req.top_k)}
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)[:500]}")

@app.post("/v1/chat")
def chat(req: ChatReq, bg: BackgroundTasks, x_api_key: str = Header(None)):
    org=check_key(x_api_key)
    real=req.user_id if req.user_id.startswith(org) else f"{org}_{req.user_id}"
    top=search_internal(real, req.message, 5)
    ans,model,_=answer_with_memory(req.message, top)
    if not ans: ans="Thoda ruk ke phir bolo."
    bg.add_task(process_and_save, real, f"User: {req.message}")
    return {"answer":ans,"model":model,"used_memories":top,"real_user":real}

@app.post("/v1/feedback")
def feedback(req: FbReq):
    conn=get_conn(); cur=conn.cursor()
    cur.execute("INSERT INTO feedback (user_id, query, memory_id, label) VALUES (%s,%s,%s,%s)",(req.user_id,req.query,req.memory_id,req.label))
    if req.label==1: cur.execute("UPDATE memories SET importance=LEAST(1.0,importance+0.05) WHERE id=%s",(req.memory_id,))
    else: cur.execute("UPDATE memories SET importance=GREATEST(0.0,importance-0.1) WHERE id=%s",(req.memory_id,))
    conn.commit(); cur.close(); conn.close()
    return {"status":"learned"}

@app.post("/v1/maintenance/backfill")
def backfill():
    conn=get_conn(); cur=conn.cursor()
    cur.execute("SELECT id, content FROM memories WHERE embedding IS NULL LIMIT 50")
    rows=cur.fetchall(); fixed=0
    for _id, content in rows:
        try:
            emb=get_embedding(content); emb_str="["+",".join(map(str,emb))+"]"
            cur.execute("UPDATE memories SET embedding=%s::vector WHERE id=%s",(emb_str,_id)); fixed+=1
        except: continue
    conn.commit(); cur.close(); conn.close()
    return {"fixed":fixed}

@app.post("/v1/maintenance/run")
def maintenance():
    conn=get_conn(); cur=conn.cursor()
    cur.execute("DELETE FROM memories WHERE status='active' AND importance<0.3 AND last_recalled_at < now() - interval '7 days' RETURNING id")
    d=cur.fetchall()
    cur.execute("UPDATE memories SET status='archived' WHERE status='active' AND importance<0.85 AND memory_type!='core' AND last_recalled_at < now() - interval '30 days' RETURNING id")
    a=cur.fetchall()
    conn.commit(); cur.close(); conn.close()
    return {"deleted":len(d),"archived":len(a)}

@app.get("/debug/wa-send")
def debug_wa_send(to: str, msg: str="hello test"):
    return {"sent":send_whatsapp(to,msg),"to":to}

@app.get("/webhook/whatsapp")
def verify_whatsapp(hub_mode: str = Query(None, alias="hub.mode"), hub_challenge: str = Query(None, alias="hub.challenge"), hub_verify_token: str = Query(None, alias="hub.verify_token")):
    if hub_verify_token==os.getenv("WHATSAPP_VERIFY_TOKEN","memory123"): return PlainTextResponse(content=hub_challenge or "")
    raise HTTPException(403,"verify failed")

@app.post("/webhook/whatsapp")
async def wa_incoming(request: Request):
    try:
        data=await request.json()
        val=data["entry"][0]["changes"][0]["value"]
        if "messages" not in val: return {"status":"ignored"}
        msg=val["messages"][0]; frm=msg["from"]; text=msg.get("text",{}).get("body","") if msg.get("type")=="text" else ""
        if not text: return {"status":"no-text"}
        top=search_internal(frm,text,5)
        ans,_,_=answer_with_memory(text,top)
        process_and_save(frm,f"User: {text}")
        send_whatsapp(frm,ans or "Busy hu, thodi der me.")
        return {"status":"replied"}
    except Exception as e:
        print(traceback.format_exc()); return {"status":"error"}
