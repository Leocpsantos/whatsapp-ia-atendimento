# WhatsApp Customer Service Assistant with AI (RAG)

[![tests](https://github.com/Leocpsantos/whatsapp-ia-atendimento/actions/workflows/tests.yml/badge.svg)](https://github.com/Leocpsantos/whatsapp-ia-atendimento/actions/workflows/tests.yml)

A customer-service chatbot for a small business (a fictional pet shop, **Pet Caju**). It answers FAQs from a knowledge base, hands the conversation to a human on request, and logs metrics. It speaks the **WhatsApp Cloud API** webhook protocol and also ships a browser simulator, so you can try it without a Meta account.

```
Customer: quanto custa banho cachorro médio
Bot:      O banho custa R$ 45 para cães pequenos, R$ 65 para médios e R$ 90 para grandes. ...
Customer: vocês vendem hamster
Bot:      Não encontrei essa informação com segurança. Para não te passar nada errado, digite ATENDENTE ...
Customer: quero falar com um atendente
Bot:      Certo, vou chamar uma pessoa da equipe. ...   (from now on the bot stays silent for this customer)
```

## How it works

1. **Retrieve:** the knowledge base (`kb/*.md`) is split by heading. A small BM25 retriever (`src/retrieval.py`, no dependencies) ignores accents and handles Portuguese variants ("abrem" finds "horário").
2. **Decide** (`src/bot.py`): greeting, handoff words ("atendente", "reclamação"...), or a question. If the best passage scores below a threshold, the bot says it does not know and offers a human. **The model is not called at all** in that case.
3. **Generate:** Google Gemini receives only the retrieved passages and must answer from them, or reply `NAO_SEI`, which becomes the safe fallback. Customer text is marked as untrusted to resist prompt injection.
4. **Degrade gracefully:** with no API key, or if the model call fails, the bot replies with the knowledge-base passage itself. It never goes silent.
5. **Log** (`src/store.py`): SQLite with outcome and latency per reply, and `GET /metrics` with the containment rate (share answered without a human).

## Design decisions

- **Grounding over fluency:** a wrong price is worse than "I don't know". Fallback and handoff are first-class outcomes, and they are counted.
- **Idempotent webhook:** Meta retries deliveries, so a message id is processed once. The endpoint always returns 200.
- **Signature check:** `X-Hub-Signature-256` is verified with the app secret when configured.
- **Privacy (LGPD):** phone numbers are stored only as a salted hash.
- **Testable without the network:** the model and the sender are injected, so the 18 tests use fakes. One test measures retrieval top-1 accuracy on 16 customer questions (must be at least 90%).

## Run it

```bash
git clone https://github.com/Leocpsantos/whatsapp-ia-atendimento.git
cd whatsapp-ia-atendimento
pip install -r requirements.txt
python -m pytest -q
uvicorn src.app:create_app --factory --reload   # open http://localhost:8000
```

Set `GEMINI_API_KEY` (see `.env.example`) to enable generated answers. To connect a real WhatsApp number, set `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_ID`, `WHATSAPP_APP_SECRET` and `VERIFY_TOKEN`, and point Meta's webhook to `/webhook`. I tested the webhook with simulated payloads, **not with a live WhatsApp number**.

## Limits

- Retrieval is lexical (BM25). With a bigger or messier knowledge base I would add embeddings and a re-ranker.
- Text messages only; audio, images and buttons are ignored.
- Handoff only silences the bot; there is no agent inbox. A real deployment needs one.

## Stack

Python 3.12 · FastAPI · BM25 retrieval · Google Gemini · SQLite · WhatsApp Cloud API · pytest · GitHub Actions
