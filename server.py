#!/usr/bin/env python3
"""
PuterAI Gateway — OpenAI-compatible API via Puter.js
Supports:
  - Plain string content  (standard OpenAI / LiteLLM)
  - Array content parts   (Kilo AI / Claude-style multimodal)
  - Streaming responses   (SSE)
"""

import json
import time
import uuid
import asyncio
import logging
from typing import Union, List, Optional, AsyncIterator

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PuterAI Gateway", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Puter endpoint ────────────────────────────────────────────────────────────
PUTER_CHAT_URL = "https://api.puter.com/drivers/call"

# ── Models ────────────────────────────────────────────────────────────────────

class ContentPart(BaseModel):
    type: str = "text"
    text: str = ""
    cache_control: Optional[dict] = None


class Message(BaseModel):
    role: str
    content: Union[str, List[ContentPart]]


class ChatRequest(BaseModel):
    model: Optional[str] = "claude-sonnet-4-5"
    messages: List[Message]
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def normalize_content(content: Union[str, List[ContentPart]]) -> str:
    """Flatten Kilo-style array content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.text for part in content
            if isinstance(part, ContentPart) and part.type == "text" and part.text
        )
    return str(content or "")


def build_puter_messages(messages: List[Message]) -> list:
    return [
        {"role": m.role, "content": normalize_content(m.content)}
        for m in messages
    ]


def make_chunk(model: str, delta: dict, finish_reason=None) -> str:
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def make_response(model: str, content: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


# ── Puter call ────────────────────────────────────────────────────────────────

async def call_puter(model: str, messages: list, stream: bool, auth_token: str) -> AsyncIterator[str]:
    """
    Calls Puter AI and yields SSE chunks (for streaming) or a single response.
    Puter uses driver interface: interface=puter-chat-completion.
    """
    payload = {
        "interface": "puter-chat-completion",
        "driver": model,
        "test_mode": False,
        "method": "complete",
        "args": {
            "messages": messages,
            "stream": stream,
        },
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}",
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        if stream:
            async with client.stream("POST", PUTER_CHAT_URL, json=payload, headers=headers) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise HTTPException(status_code=resp.status_code, detail=body.decode())
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            token = data.get("text", "") or data.get("content", "")
                            if token:
                                yield make_chunk(model, {"role": "assistant", "content": token})
                        except Exception:
                            pass
            yield make_chunk(model, {}, finish_reason="stop")
            yield "data: [DONE]\n\n"
        else:
            resp = await client.post(PUTER_CHAT_URL, json=payload, headers=headers)
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
            data = resp.json()
            # Puter wraps response in result.message or result
            result = data.get("result", data)
            message = result.get("message", result)
            content = ""
            if isinstance(message, dict):
                raw = message.get("content", "")
                if isinstance(raw, list):
                    content = "\n".join(p.get("text", "") for p in raw if isinstance(p, dict))
                else:
                    content = str(raw)
            elif isinstance(message, str):
                content = message
            yield content


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "ok", "message": "PuterAI Gateway running. Use /v1/chat/completions"}


@app.get("/v1/models")
async def list_models():
    models = [
        "claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5",
        "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
        "gemini-2.0-flash", "gemini-1.5-pro",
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
    # ── Extract auth token from bridge cookie or Authorization header ──
    auth_token = ""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        if token not in ("", "no-key", "sk-no-key"):
            auth_token = token

    if not auth_token:
        # Try to get from cookies (set by /bridge page)
        auth_token = request.cookies.get("puter_auth_token", "")

    if not auth_token:
        raise HTTPException(
            status_code=401,
            detail="No Puter auth token found. Open /bridge first to authenticate."
        )

    model = body.model or "claude-sonnet-4-5"
    puter_messages = build_puter_messages(body.messages)
    do_stream = body.stream or False

    if do_stream:
        async def stream_gen():
            yield make_chunk(model, {"role": "assistant", "content": ""})
            async for chunk in call_puter(model, puter_messages, stream=True, auth_token=auth_token):
                yield chunk

        return StreamingResponse(stream_gen(), media_type="text/event-stream")
    else:
        content = ""
        async for chunk in call_puter(model, puter_messages, stream=False, auth_token=auth_token):
            content = chunk
        return JSONResponse(make_response(model, content))


# ── Bridge page (stores Puter token in cookie) ────────────────────────────────

BRIDGE_HTML = """<!DOCTYPE html>
<html>
<head>
  <title>PuterAI Bridge</title>
  <script src="https://js.puter.com/v2/"></script>
  <style>
    body { font-family: sans-serif; max-width: 600px; margin: 60px auto; text-align: center; }
    .status { padding: 16px; border-radius: 8px; margin: 20px 0; font-weight: bold; }
    .ok  { background: #d4edda; color: #155724; }
    .err { background: #f8d7da; color: #721c24; }
    .info{ background: #d1ecf1; color: #0c5460; }
  </style>
</head>
<body>
  <h1>PuterAI Gateway Bridge</h1>
  <div id="status" class="status info">Authenticating with Puter...</div>
  <p>Keep this tab open while using the gateway.</p>
  <script>
    (async () => {
      try {
        const token = await puter.auth.getAuthToken();
        document.cookie = "puter_auth_token=" + token + "; path=/; SameSite=Lax";
        document.getElementById("status").className = "status ok";
        document.getElementById("status").textContent = "Authenticated! Bridge is active.";
      } catch (e) {
        document.getElementById("status").className = "status err";
        document.getElementById("status").textContent = "Auth failed: " + e;
      }
    })();
  </script>
</body>
</html>
"""


@app.get("/bridge", response_class=HTMLResponse)
async def bridge():
    return HTMLResponse(content=BRIDGE_HTML)


# ── Simple chat UI ────────────────────────────────────────────────────────────

CHAT_HTML = """<!DOCTYPE html>
<html>
<head>
  <title>PuterAI Chat</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: sans-serif; display: flex; flex-direction: column; height: 100vh; background: #f5f5f5; }
    #messages { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
    .msg { max-width: 75%; padding: 10px 14px; border-radius: 12px; white-space: pre-wrap; }
    .user { background: #0d6efd; color: white; align-self: flex-end; }
    .assistant { background: white; color: #333; align-self: flex-start; box-shadow: 0 1px 3px rgba(0,0,0,.1); }
    #form { display: flex; gap: 8px; padding: 16px; background: white; border-top: 1px solid #ddd; }
    #input { flex: 1; padding: 10px; border: 1px solid #ccc; border-radius: 8px; font-size: 15px; }
    #send { padding: 10px 20px; background: #0d6efd; color: white; border: none; border-radius: 8px; cursor: pointer; }
    #model-select { padding: 8px; border: 1px solid #ccc; border-radius: 8px; }
  </style>
</head>
<body>
  <div style="background:#0d6efd;color:white;padding:12px 20px;display:flex;align-items:center;gap:12px;">
    <b>PuterAI Chat</b>
    <select id="model-select">
      <option value="claude-sonnet-4-5">Claude Sonnet 4.5</option>
      <option value="claude-opus-4-5">Claude Opus 4.5</option>
      <option value="claude-haiku-4-5">Claude Haiku 4.5</option>
      <option value="gpt-4o">GPT-4o</option>
      <option value="gpt-4o-mini">GPT-4o mini</option>
      <option value="gemini-2.0-flash">Gemini 2.0 Flash</option>
    </select>
  </div>
  <div id="messages"></div>
  <form id="form">
    <input id="input" placeholder="Type a message..." autocomplete="off"/>
    <button id="send" type="submit">Send</button>
  </form>
  <script>
    const messages = [];
    const form = document.getElementById("form");
    const input = document.getElementById("input");
    const msgsDiv = document.getElementById("messages");
    const modelSel = document.getElementById("model-select");

    function addMsg(role, text) {
      const div = document.createElement("div");
      div.className = "msg " + role;
      div.textContent = text;
      msgsDiv.appendChild(div);
      msgsDiv.scrollTop = msgsDiv.scrollHeight;
      return div;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      messages.push({role:"user", content: text});
      addMsg("user", text);
      const aDiv = addMsg("assistant", "...");
      let result = "";
      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: {"Content-Type":"application/json"},
          body: JSON.stringify({model: modelSel.value, messages, stream: true})
        });
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        aDiv.textContent = "";
        while (true) {
          const {done, value} = await reader.read();
          if (done) break;
          const lines = decoder.decode(value).split("\\n");
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (data === "[DONE]") break;
            try {
              const chunk = JSON.parse(data);
              const token = chunk.choices?.[0]?.delta?.content || "";
              result += token;
              aDiv.textContent = result;
              msgsDiv.scrollTop = msgsDiv.scrollHeight;
            } catch {}
          }
        }
        messages.push({role:"assistant", content: result});
      } catch (err) {
        aDiv.textContent = "Error: " + err;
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
