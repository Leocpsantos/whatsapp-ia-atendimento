"""FastAPI app: WhatsApp Cloud API webhook, a browser simulator and a metrics endpoint."""
import hashlib
import hmac
import os
from pathlib import Path
from typing import Callable

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from src.bot import Bot, GeminiLLM
from src.retrieval import Retriever, load_chunks
from src.store import Store

GRAPH_URL = "https://graph.facebook.com/v21.0/{phone_id}/messages"


def extract_messages(payload: dict) -> list[dict]:
    """Text messages inside a WhatsApp Cloud API webhook payload (status updates and media are ignored)."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []):
                if m.get("type") == "text":
                    out.append({"from": m["from"], "id": m.get("id"), "text": m["text"]["body"]})
    return out


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def whatsapp_sender() -> Callable[[str, str], None]:
    token, phone_id = os.getenv("WHATSAPP_TOKEN"), os.getenv("WHATSAPP_PHONE_ID")

    def send(to: str, text: str) -> None:
        if not (token and phone_id):
            return  # simulator mode: nothing to deliver
        httpx.post(GRAPH_URL.format(phone_id=phone_id), timeout=15, headers={"Authorization": f"Bearer {token}"},
                   json={"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}})
    return send


class SimulatedMessage(BaseModel):
    user: str
    text: str


def create_app(bot: Bot | None = None, sender: Callable[[str, str], None] | None = None) -> FastAPI:
    if bot is None:
        key = os.getenv("GEMINI_API_KEY")
        bot = Bot(Store(), Retriever(load_chunks()), GeminiLLM(key, os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")) if key else None)
    sender = sender or whatsapp_sender()
    app = FastAPI(title="Pet Caju WhatsApp assistant")

    @app.get("/webhook")
    def verify(request: Request):
        q = request.query_params
        if q.get("hub.mode") == "subscribe" and q.get("hub.verify_token") == os.getenv("VERIFY_TOKEN", "dev-token"):
            return PlainTextResponse(q.get("hub.challenge", ""))
        raise HTTPException(403, "verification failed")

    @app.post("/webhook")
    async def receive(request: Request):
        body = await request.body()
        secret = os.getenv("WHATSAPP_APP_SECRET")
        if secret and not verify_signature(secret, body, request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(401, "bad signature")
        for m in extract_messages(await request.json()):
            reply = bot.handle(m["from"], m["text"], m["id"])
            if reply:
                sender(m["from"], reply)
        return {"status": "ok"}  # always 200 so Meta does not retry

    @app.post("/simulate")
    def simulate(msg: SimulatedMessage):
        return {"reply": bot.handle(msg.user, msg.text)}

    @app.get("/metrics")
    def metrics():
        return bot.store.metrics()

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "chat.html").read_text(encoding="utf-8")

    return app
