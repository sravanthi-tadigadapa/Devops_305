# Yash Graphix Customer Requirements Agent

A Telegram assistant that collects product requirements one question at a time,
uses Groq to extract explicitly supplied details, retrieves grounded answers from
a local Chroma knowledge base, and writes an order to Google Sheets only after
the customer confirms the summary.

The product catalogue is sourced from the public Yash Graphix website and
contains concise descriptions, source URLs, published product options, and a
product-specific collection schema. It does not claim prices, stock, or
delivery timelines. Some products have no published technical options; the bot
flags those answers for Yash Graphix to verify. Product pages were reviewed on
2026-12-04; confirm details with the team because website content can change.

## Project files

- `main.py` starts Telegram polling.
- `main.py` also redacts token-shaped strings and configured secrets from logs.
- `config.py` loads and validates environment configuration.
- `agents/extraction_agent.py` extracts updates from a message using Groq.
- `agents/requirement_agent.py` merges validated answers, identifies catalogue
  matches, and selects sequential questions from each product's schema.
- `models/requirements_model.py` validates customer answers and the product
  fields collected by the agent.
- `integrations/telegram_bot.py` handles Telegram commands, per-user state,
  confirmation and editing.
- `integrations/google_sheets.py` creates/uses `Customer_Requirements` and
  avoids duplicate rows by order ID.
- `integrations/chroma_db.py` upserts the catalogue into Chroma and performs
  product-filtered semantic search.
- `knowledge_base/product_catalogue.json` contains product records, their
  source URLs, published options, fields to collect, and verification flags.

## Requirements

- Python 3.10–3.13 (use a Python version supported by ChromaDB and its embedding
  runtime)
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- A Groq API key
- A Google Cloud service account with the Google Sheets API enabled
- A Google spreadsheet shared with the service account's email address

## Setup

From this directory, create and activate a virtual environment, then install
dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN`, `GROQ_API_KEY`,
and `GOOGLE_SHEET_ID`. The bot token and API key must be treated as secrets.

### Google Sheets credentials

1. In Google Cloud Console, create/select a project and enable the Google Sheets
   API.
2. Create a service account and download its JSON key.
3. Store the key at `credentials/service_account.json` (or configure
   `GOOGLE_SERVICE_ACCOUNT_FILE` to point to it). Do not commit this file.
4. Share the target spreadsheet with the service account's `client_email` and
   grant Editor access.
5. Put the spreadsheet ID (the portion between `/d/` and `/edit` in its URL) in
   `GOOGLE_SHEET_ID`.

The bot creates a worksheet named `Customer_Requirements` if it is missing. If
the worksheet already exists, its first row must exactly match the required
headers in `integrations/google_sheets.py`.

## Run

```powershell
python main.py
```

Start a conversation with your bot in Telegram. `/neworder` starts a fresh
collection, `/cancel` clears the current user's collection, `/help` lists
commands, and `/status` explains how to ask the Yash Graphix team about an
existing order. Order data is persisted locally using Telegram's pickle
persistence. Protect the `data` directory as it contains customer information.

The bot asks for a phone number because Telegram does not expose a user's phone
number automatically. If a product name is ambiguous, it asks the customer to
choose from likely catalogue matches. A product not listed on the site can be
entered as `custom product: <name>` and is marked for team verification.
Questions follow the selected product's `required_fields`; values published on
the website are offered as options with the source link, while unavailable
details are explicitly flagged for verification. Expected delivery date and
additional instructions are asked as optional questions and can be skipped.

## Test

```powershell
python -m pytest
```

Tests cover requirement validation, product-specific question selection,
catalogue fields and source URLs, ambiguous product matching, safe logging, and
mocked confirmation/Sheets duplicate protection. Live Telegram, Groq, Chroma,
and Google Sheets connections still require valid external credentials and
permissions. Google Sheets is contacted only when a customer confirms an order.

## Operational notes

- A confirmation callback is idempotent for the same order ID; saving failures
  are logged and leave the confirmation available to retry.
- The order is not submitted until the customer presses **Confirm Requirements**.
- If an answer is not present in the website knowledge base, the bot directs
  the customer to the Yash Graphix team rather than inventing details.
- Logs redact Telegram/Groq token-shaped values and configured keys.
- Chroma's persistent data and the Telegram state file are local to this
  installation. Back them up securely, and restrict access to the machine.
