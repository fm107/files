#!/usr/bin/env python3
"""
PuterAI Gateway v3.2 - OpenAI-compatible proxy via Puter's native OpenAI endpoint
Supports:
  - Plain string content  (standard OpenAI / LiteLLM)
  - Array content parts   (Kilo AI / Claude-style multimodal)
  - None / empty content  (tool calls, assistant placeholders)
  - Streaming responses   (SSE, byte-perfect forwarding)

Auth: Set PUTER_TOKEN env var, OR paste token in /bridge UI.
Puter token: go to https://puter.com/dashboard and click Copy.
"""

import os
import json
import logging
from typing import Union, List, Optional, Any

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PuterAI Gateway", version="3.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PUTER_BASE_URL = "https://api.puter.com/puterai/openai/v1"

_token_store: dict = {"token": os.environ.get("PUTER_TOKEN", "")}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ContentPart(BaseModel):
    type: str = "text"
    text: str = ""
    cache_control: Optional[dict] = None


class Message(BaseModel):
    role: str
    content: Optional[Union[str, List[Any]]] = None


class ChatRequest(BaseModel):
    model: Optional[str] = "claude-sonnet-4-5"
    messages: List[Message]
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_content(content: Optional[Union[str, List[Any]]]) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    text = part.get("text", "")
                    if text:
                        parts.append(text)
            elif isinstance(part, ContentPart):
                if part.type == "text" and part.text:
                    parts.append(part.text)
            elif isinstance(part, str) and part:
                parts.append(part)
        return "\n".join(parts)
    return str(content)


def build_messages(messages: List[Message]) -> list:
    result = []
    for m in messages:
        content = normalize_content(m.content)
        if not content.strip():
            logger.debug("Skipping empty-content message role=%s", m.role)
            continue
        result.append({"role": m.role, "content": content})
    return result


def get_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        if token and token not in ("no-key", "sk-no-key", ""):
            return token
    cookie_token = request.cookies.get("puter_token", "")
    if cookie_token:
        return cookie_token
    return _token_store.get("token", "")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "status": "ok",
        "version": "3.2.0",
        "message": "PuterAI Gateway running.",
        "token_set": bool(_token_store.get("token")),
        "bridge": "http://localhost:8000/bridge",
    }


@app.get("/v1/models")
async def list_models():
    models = [
        "claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5",
        "claude-opus-4-7",
        "gpt-4o", "gpt-4o-mini", "gpt-5-nano",
        "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-1.5-pro",
        "grok-4-1-fast",
        "deepseek-chat", "deepseek-reasoner",
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    ]
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "puter"} for m in models],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request, body: ChatRequest):
    token = get_token(request)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="No Puter token. Open http://localhost:8000/bridge and paste your token from https://puter.com/dashboard",
        )

    model = body.model or "claude-sonnet-4-5"
    messages = build_messages(body.messages)
    do_stream = body.stream or False

    if not messages:
        raise HTTPException(status_code=400, detail="No valid messages after normalization.")

    payload: dict = {"model": model, "messages": messages}
    if do_stream:
        payload["stream"] = True
    if body.temperature is not None:
        payload["temperature"] = body.temperature
    if body.max_tokens is not None:
        payload["max_tokens"] = body.max_tokens

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    logger.info("-> Puter | model=%s | messages=%d | stream=%s", model, len(messages), do_stream)

    if do_stream:
        async def stream_gen():
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    async with client.stream(
                        "POST",
                        f"{PUTER_BASE_URL}/chat/completions",
                        json=payload,
                        headers=headers,
                    ) as resp:
                        if resp.status_code != 200:
                            body_bytes = await resp.aread()
                            error_msg = body_bytes.decode()
                            logger.error("Puter error %d: %s", resp.status_code, error_msg)
                            error = {"error": {"message": error_msg, "code": resp.status_code}}
                            yield f"data: {json.dumps(error)}\n\n"
                            return

                        # Read raw bytes and forward as-is — preserves exact SSE framing
                        # that Puter sends so clients (Kilo, LiteLLM, etc.) parse correctly
                        buffer = ""
                        async for chunk in resp.aiter_text():
                            buffer += chunk
                            # Yield complete SSE messages (terminated by \n\n)
                            while "\n\n" in buffer:
                                message, buffer = buffer.split("\n\n", 1)
                                message = message.strip()
                                if message:
                                    yield message + "\n\n"

                        # Flush any remaining buffer
                        if buffer.strip():
                            yield buffer.strip() + "\n\n"

                        # Always end with [DONE]
                        yield "data: [DONE]\n\n"

            except Exception as e:
                logger.error("Stream error: %s", e)
                error = {"error": {"message": str(e), "code": 500}}
                yield f"data: {json.dumps(error)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )
    else:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{PUTER_BASE_URL}/chat/completions",
                json=payload,
                headers=headers,
            )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return JSONResponse(resp.json())


# ---------------------------------------------------------------------------
# Bridge page
# ---------------------------------------------------------------------------

BRIDGE_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>PuterAI Bridge</title>
  <style>
    body { font-family: sans-serif; max-width: 560px; margin: 60px auto; padding: 0 20px; }
    h1 { color: #1a1a2e; }
    .card { background: #f8f9fa; border-radius: 10px; padding: 24px; margin: 20px 0; }
    .status { padding: 12px 16px; border-radius: 8px; margin: 16px 0; font-weight: 600; }
    .ok   { background: #d4edda; color: #155724; }
    .err  { background: #f8d7da; color: #721c24; }
    .info { background: #d1ecf1; color: #0c5460; }
    input { width: 100%; padding: 10px; border: 1px solid #ccc; border-radius: 6px;
            font-family: monospace; font-size: 13px; margin: 8px 0; box-sizing: border-box; }
    button { padding: 10px 24px; background: #0d6efd; color: white; border: none;
             border-radius: 6px; cursor: pointer; font-size: 15px; }
    button:hover { background: #0b5ed7; }
    a { color: #0d6efd; }
    code { background: #eee; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
  </style>
</head>
<body>
  <h1>PuterAI Gateway Bridge</h1>
  <div id="status" class="status info">Checking token status...</div>
  <div class="card">
    <b>Step 1:</b> Go to <a href="https://puter.com/dashboard" target="_blank">puter.com/dashboard</a>
    and click <b>Copy</b> to copy your auth token.<br><br>
    <b>Step 2:</b> Paste it below and click Save.
    <br><br>
    <input type="password" id="token-input" placeholder="Paste your Puter auth token here..." />
    <br>
    <button onclick="saveToken()">Save Token</button>
    <button onclick="clearToken()" style="background:#6c757d;margin-left:8px">Clear</button>
  </div>
  <div class="card">
    <b>Or set via environment variable:</b><br>
    <code>set PUTER_TOKEN=your_token_here</code><br>
    then restart the server — no bridge needed.
  </div>
  <script>
    async function checkStatus() {
      try {
        const r = await fetch('/');
        const d = await r.json();
        const el = document.getElementById('status');
        if (d.token_set) {
          el.className = 'status ok';
          el.textContent = 'Token is set! Gateway is ready.';
        } else {
          el.className = 'status info';
          el.textContent = 'No token set. Paste your Puter token below.';
        }
      } catch(e) {}
    }
    async function saveToken() {
      const token = document.getElementById('token-input').value.trim();
      if (!token) { alert('Please paste your token first.'); return; }
      const r = await fetch('/set-token', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({token})
      });
      const d = await r.json();
      if (d.ok) {
        document.cookie = 'puter_token=' + token + '; path=/; SameSite=Lax';
        document.getElementById('status').className = 'status ok';
        document.getElementById('status').textContent = 'Token saved! Gateway is ready.';
        document.getElementById('token-input').value = '';
      }
    }
    async function clearToken() {
      await fetch('/set-token', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({token: ''})
      });
      document.cookie = 'puter_token=; path=/; max-age=0';
      document.getElementById('status').className = 'status info';
      document.getElementById('status').textContent = 'Token cleared.';
    }
    checkStatus();
  </script>
</body>
</html>
"""


@app.get("/bridge", response_class=HTMLResponse)
async def bridge():
    return HTMLResponse(content=BRIDGE_HTML)


@app.post("/set-token")
async def set_token(request: Request):
    data = await request.json()
    token = data.get("token", "").strip()
    _token_store["token"] = token
    logger.info("Token %s", "set" if token else "cleared")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Chat UI
# ---------------------------------------------------------------------------

CHAT_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>PuterAI Chat</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: sans-serif; display: flex; flex-direction: column; height: 100vh; background: #f0f2f5; }
    #topbar { background: #1a1a2e; color: white; padding: 12px 20px;
              display: flex; align-items: center; gap: 12px; }
    #topbar b { font-size: 16px; }
    select { padding: 6px 10px; border-radius: 6px; border: none; background: #2d2d4e; color: white; }
    #messages { flex: 1; overflow-y: auto; padding: 20px;
                display: flex; flex-direction: column; gap: 12px; }
    .msg { max-width: 78%; padding: 10px 14px; border-radius: 12px; white-space: pre-wrap; line-height: 1.5; }
    .user { background: #0d6efd; color: white; align-self: flex-end; border-radius: 12px 12px 2px 12px; }
    .assistant { background: white; color: #222; align-self: flex-start;
                 box-shadow: 0 1px 3px rgba(0,0,0,.1); border-radius: 12px 12px 12px 2px; }
    #form { display: flex; gap: 8px; padding: 14px 16px; background: white; border-top: 1px solid #ddd; }
    #input { flex: 1; padding: 10px 14px; border: 1px solid #ccc; border-radius: 20px;
             font-size: 15px; outline: none; }
    #send { padding: 10px 22px; background: #0d6efd; color: white;
            border: none; border-radius: 20px; cursor: pointer; font-size: 15px; }
  </style>
</head>
<body>
  <div id="topbar">
    <b>PuterAI Chat</b>
    <select id="model">
      <option value="claude-sonnet-4-5">Claude Sonnet 4.5</option>
      <option value="claude-opus-4-5">Claude Opus 4.5</option>
      <option value="claude-haiku-4-5">Claude Haiku 4.5</option>
      <option value="claude-opus-4-7">Claude Opus 4.7</option>
      <option value="gpt-4o">GPT-4o</option>
      <option value="gpt-4o-mini">GPT-4o mini</option>
      <option value="gpt-5-nano">GPT-5 nano</option>
      <option value="gemini-2.5-flash-lite">Gemini 2.5 Flash Lite</option>
      <option value="gemini-2.0-flash">Gemini 2.0 Flash</option>
      <option value="grok-4-1-fast">Grok 4.1 Fast</option>
    </select>
  </div>
  <div id="messages"></div>
  <form id="form">
    <input id="input" placeholder="Type a message..." autocomplete="off" />
    <button id="send" type="submit">Send</button>
  </form>
  <script>
    const history = [];
    const form = document.getElementById('form');
    const input = document.getElementById('input');
    const msgsDiv = document.getElementById('messages');
    const modelSel = document.getElementById('model');

    function addMsg(role, text) {
      const d = document.createElement('div');
      d.className = 'msg ' + role;
      d.textContent = text;
      msgsDiv.appendChild(d);
      msgsDiv.scrollTop = msgsDiv.scrollHeight;
      return d;
    }

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const text = input.value.trim();
      if (!text) return;
      input.value = '';
      history.push({role: 'user', content: text});
      addMsg('user', text);
      const aDiv = addMsg('assistant', '...');
      let result = '';
      try {
        const res = await fetch('/v1/chat/completions', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({model: modelSel.value, messages: history, stream: true})
        });
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        aDiv.textContent = '';
        while (true) {
          const {done, value} = await reader.read();
          if (done) break;
          for (const line of decoder.decode(value).split('\n')) {
            if (!line.startsWith('data:')) continue;
            const d = line.slice(5).trim();
            if (d === '[DONE]') break;
            try {
              const token = JSON.parse(d).choices?.[0]?.delta?.content || '';
              result += token;
              aDiv.textContent = result;
              msgsDiv.scrollTop = msgsDiv.scrollHeight;
            } catch {}
          }
        }
        history.push({role: 'assistant', content: result});
      } catch (err) {
        aDiv.textContent = 'Error: ' + err;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/chat", response_class=HTMLResponse)
async def chat_ui():
    return HTMLResponse(content=CHAT_HTML)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
