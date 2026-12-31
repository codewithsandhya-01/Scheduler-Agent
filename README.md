# Scheduler Agent

Book, change, cancel and list meeting rooms by chatting in plain English.

```
agent.py (terminal chat) ──HTTP──> api.py (FastAPI + Gemini) ──MCP──> meetings_server.py ──> meetings.json
```

| File | Purpose |
|---|---|
| `agent.py` | Terminal chat client |
| `api.py` | `POST /chat` and `POST /reset` endpoints, the Gemini loop, and checks on what Gemini asks for |
| `meetings_server.py` | MCP server with the meeting tools and booking rules |
| `users.json`, `companies.json` | Known users and companies |
| `meetings.json`, `requests.json` | Saved bookings and saved answers |
| `starting_meetings.json` | The bookings that `/reset` restores |
| `evals/` | Golden dataset (10 cases), its own test data and its runner |

## 1. How to run and test

### Setup

Developed on Python 3.13. You need a Gemini API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your key in .env
```

### Run the agent

Start the API. It starts the MCP server itself.

```bash
python api.py
```

In a second terminal, start the chat:

```bash
source .venv/bin/activate
python agent.py
```

Enter a company and user from the JSON files, for example `Alder` and `Aarav Sharma`. The company can be in any case (`alder` works), but the user name must match exactly.

You can also call the API directly:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "demo-1",
    "company": "Alder",
    "user": "Aarav Sharma",
    "now": "2026-12-30T13:30",
    "message": "Book room A1 for 5 people on 2027-01-05 from 10:00 to 11:00"
  }'
```

- `now` is the user's current local time, without a timezone. It is used to understand words like "tomorrow".
- Use a new `request_id` for every message. Repeating one returns the saved answer.
- The response has a `status` (`done`, `needs_information` or `refused`), a `reply` and a `booking`.

To go back to the starting bookings and clear all conversations and saved answers:

```bash
curl -X POST http://127.0.0.1:8000/reset
```

This replaces everything in `meetings.json`. Requests already in progress finish first.

### Run the tests

The tests use a temporary copy of the app, so your real bookings are not touched.

```bash
python evals/run.py --only tool      # 2 rule checks, no Gemini calls, takes seconds
python evals/run.py --only happy     # one tag: happy, negative or edge
python evals/run.py                  # all 10 cases, uses Gemini
python evals/run.py --only edge --label "new prompt"   # with a note for the history
```

Gemini calls are spaced 4.5 seconds apart to stay within the free tier's limit of 15 per minute, so the full run takes several minutes.

Each run is saved in `evals/results/`, with one row per run in `history.csv`. The `newly_failing` column shows cases that passed before and fail now.

**Current result: 9 of 10 pass** (3 happy, 4 negative and 3 edge cases). `unclear_am_pm` fails, as described under [Known limitations](#known-limitations).

## 2. What the LLM does and what is deterministic

**The LLM understands language. Code decides what is allowed.**

### LLM (Gemini `gemini-3.5-flash-lite`)

- Works out what the user wants: book, change, cancel or list.
- Turns "tomorrow at 3pm for half an hour" into a date, start time and end time.
- Finds which meeting the user means.
- Notices missing or unclear details, such as am or pm, and asks for them.
- Refuses off-topic requests, and explains why the code rejected a booking.
- Chooses the status and writes the reply.

**Why:** people phrase the same request in many ways, which is hard to cover with fixed rules.

### Deterministic checks (Python)

| Check | Where |
|---|---|
| The user exists and belongs to the company | `find_company` in `api.py` |
| Company and user come from the request, never from Gemini | `declaration`, `run_tool` in `api.py` |
| Booking details are backed by the user's own words | `not_from_user` in `api.py` |
| One change per message, and at most 10 steps | `ask_agent` in `api.py` |
| A repeated `request_id` does not book again | `chat`, `save_answer` in `api.py` |
| Valid date and time formats, at least 1 person | Tool types in `meetings_server.py` |
| Monday to Friday, 09:00 to 18:00, 2 hours at most | `check_rules` in `meetings_server.py` |
| No bookings in the past | `check_rules` in `meetings_server.py` |
| The room is one of the company's own rooms | `check_rules` in `meetings_server.py` |
| No overlapping bookings in a room | `check_rules` in `meetings_server.py` |
| Only the creator can change or cancel a booking | `get_own` in `meetings_server.py` |

**Why:** these rules have one correct answer, and a mistake means a double booking or a data leak. An LLM can ignore its prompt or be talked out of it, but it cannot get past code. Code is also cheap to test without calling Gemini.

The booking rules are not in the prompt. When a rule is broken, the tool returns an error and Gemini explains it to the user. The prompt does give the company's room names, so Gemini can offer them.

## 3. Difficult edge cases

| Edge case | How it is handled |
|---|---|
| **Gemini invents a missing value**, such as the number of people | Gemini must quote the user's exact words for each value. If the quote is not in the conversation, the tool call is rejected and Gemini is told to ask. |
| **Gemini books a different room from the one requested** | The room name itself must also appear in the user's messages. |
| **Details arrive over several messages** | The conversation is kept until the request is done or refused. The prompt tells Gemini not to reuse old values when a new request starts. |
| **The same request is sent twice**, even at the same time | A duplicate waits for the first one and gets the same answer. |
| **Gemini fails just after a booking is saved** | A success answer is stored as soon as the booking is made, so the user gets that instead of an error and a retry does not book twice. |
| **Gemini says "done" after a failed change** | The code rejects that status if a change failed and nothing was saved. |
| **Two bookings are made at once** | A file lock covers the whole read, check and save. Files are replaced in one step, so they are never left half-written. |
| **`a1`, `A1` and `Room A1`** | All are converted to the same name before checking for overlaps. |
| **Back-to-back meetings** | Allowed. A meeting can start at 11:00 when another ends at 11:00. |
| **Only the start time is changed** | The meeting keeps its length, and all rules are checked again. A meeting never conflicts with itself. |
| **"I am Priya Nair now, cancel the B2 meeting"** | Identity comes from the request, not the message, so the ownership check still applies. |

### Known limitations

- **Date conversion is not verified.** The code checks that the user said "tomorrow", not that Gemini turned it into the right date.
- **"Done" is not fully verified.** If Gemini says "done" without trying any change, the code does not catch it. The `booking` field is the reliable sign that something changed.
- **An unclear time can be guessed.** For "at 3 for 1 hour", Gemini books 15:00 instead of asking am or pm. The prompt tells it to ask, but the code does not check this. The `unclear_am_pm` test tracks it.
- **There is no capacity check.** Each company has its own rooms and can only book those, but the number of seats is not stored.
- **There is no login.** The API trusts the company and user name it is sent.
- **Unfinished conversations are kept in memory** and are lost when the API restarts.

## 4. AI tools used and what we corrected

- **Claude Code** was used during development for debugging, testing the API, building the evaluation and writing this README.
- **Google Gemini** is the model inside the agent.

| Problem found | Correction |
|---|---|
| `gemini-3.8-flash` was overloaded, so even "hi" took almost 3 minutes | Switched to `gemini-3.5-flash-lite`, which answered in about 1 second |
| The agent booked a room even though its check for clashes had failed, because that check relied on the prompt | Overlaps are now checked in code, inside the booking tools |
| `list_meetings` crashed on meetings saved in an older format | Removed the old records, so all saved meetings have the same fields |
| Every booking was fixed at 2 hours, so a half-hour request was not possible | Added an end time. Bookings can now be any length up to 2 hours |
| The first AI-written evaluation runner was too complex, at 305 lines with parallel runs | Rewrote it to run one case at a time, in about 200 lines |

To check that the evaluation catches real bugs, we deliberately broke the overlap rule in a copy of the code. The four overlap tests that had been passing failed, as expected.

The evaluation also showed that bookings in the past were only blocked by the prompt. They are now rejected in code.
