"""Run the golden dataset and track the results.

    python evals/run.py                 all cases
    python evals/run.py --only tool     booking rules only (fast, no Gemini)
    python evals/run.py --only happy    one tag: happy, negative or edge; a case id works too

Cases are in golden.jsonl. Each starts from seed.json, as Aarav Sharma of Alder.
"effect" is how the saved meetings must change; {} means nothing may change.
The companies, users and rooms are in evals/data, separate from the app's own.
Runs on a temporary copy of the app, so your real meetings are never touched.
"""
import argparse
import asyncio
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from google import genai
from google.genai import types

HERE = Path(__file__).parent
RESULTS = HERE / "results"
NOW = "2026-12-30T13:30"  # a Wednesday
SECONDS_PER_CALL = 4.5  # the Gemini free tier allows 15 calls per minute
ME = {"company": "Alder", "user": "Aarav Sharma"}


def slow_gemini():
    """A Gemini client that spaces out its calls, to stay within the quota."""
    retry = types.HttpRetryOptions(attempts=5, initial_delay=5)
    client = genai.Client(http_options=types.HttpOptions(timeout=60_000, retry_options=retry))
    models = client.aio.models
    generate = models.generate_content
    next_call = 0.0

    async def wait_then_generate(**kwargs):
        nonlocal next_call
        await asyncio.sleep(max(0, next_call - time.monotonic()))
        next_call = time.monotonic() + SECONDS_PER_CALL
        return await generate(**kwargs)

    models.generate_content = wait_then_generate
    return client


async def check_agent(api, case) -> list[str]:
    """Send the messages and check each answer."""
    problems = []
    for i, turn in enumerate(case["turns"], 1):
        person = {field: case.get(field, ME[field]) for field in ME}
        request_id = f"{case['id']}-{turn.get('request_id', i)}"
        answer = await api.chat(
            api.AgentRequest(**person, request_id=request_id, now=NOW, message=turn["message"])
        )
        reply = answer.reply.lower()
        ok = (
            answer.status in turn["status"]
            and all(text.lower() in reply for text in turn.get("reply_has", []))
            and not any(text.lower() in reply for text in turn.get("reply_lacks", []))
        )
        if not ok:
            problems.append(f"turn {i}: expected {turn}, got {answer.status}: {answer.reply}")
    return problems


async def check_tool(api, case) -> list[str]:
    """Call one tool directly and check its error."""
    session = api.app.state.session
    if "message" in case:  # also checks that the values come from the user's message
        request = api.AgentRequest(**ME, request_id="1", now=NOW, message=case["message"])
        output, _ = await api.run_tool(session, request, case["tool"], case["args"], case["message"])
        error = output.get("error", "")
    else:
        now = {} if case["tool"] == "cancel_meeting" else {"now": NOW}
        result = await session.call_tool(case["tool"], case["args"] | ME | now)
        error = result.content[0].text if result.is_error else ""
    expected = case["error"] or ""
    ok = expected.lower() in error.lower() if expected else not error
    return [] if ok else [f"expected error {expected!r}, got {error!r}"]


def check_saved(case, seed, saved) -> list[str]:
    """Compare the saved meetings with the seed plus the expected effect."""
    expected, effect = dict(seed), case["effect"]
    if "create" in effect:
        expected["new"] = effect["create"] | {"company": ME["company"], "created_by": ME["user"], "status": "booked"}
    for meeting_id, fields in effect.get("change", {}).items():
        expected[meeting_id] = expected[meeting_id] | fields
    if "cancel" in effect:
        expected[effect["cancel"]] = expected[effect["cancel"]] | {"status": "cancelled"}

    def comparable(meetings):  # new ids are random, so ignore ids
        return sorted(str(sorted((k, v) for k, v in m.items() if k != "id")) for m in meetings.values())

    ok = comparable(expected) == comparable(saved)
    changed = [m for m in saved.values() if m not in seed.values()]
    return [] if ok else [f"expected change {effect}, but new or changed meetings are {changed}"]


async def run_case(api, case, seed) -> dict:
    api.answers.clear()
    api.pending.clear()
    db = api.FOLDER / "meetings.json"
    db.write_text(json.dumps(seed))
    check = check_tool if case["type"] == "tool" else check_agent
    try:
        problems = await check(api, case)
        problems += check_saved(case, seed, json.loads(db.read_text()))
        result = "fail" if problems else "pass"
    except HTTPException as e:
        gemini_down = e.detail.startswith(("Gemini error", "Could not reach"))
        result, problems = "error" if gemini_down else "fail", [e.detail]
    except Exception as e:
        result, problems = "fail", [repr(e)]
    print(f"{result.upper():5} {case['id']}", *problems, sep="\n      " if problems else " ", flush=True)
    return {"id": case["id"], "result": result, "problems": problems}


def previous_results(model) -> dict[str, str]:
    """The latest pass or fail of each case with this model."""
    latest = {}
    for path in sorted(RESULTS.glob("*.json")):
        run = json.loads(path.read_text())
        if run["model"] == model:
            latest |= {c["id"]: c["result"] for c in run["cases"] if c["result"] != "error"}
    return latest


def save_run(label, only, model, cases) -> dict:
    """Write results/<run>.json and add a row to results/history.csv."""
    before = previous_results(model)
    results = [c["result"] for c in cases]
    passed, failed = results.count("pass"), results.count("fail")
    row = {
        "run": f"{datetime.now():%Y%m%d-%H%M%S}",
        "label": label,
        "model": model,
        "only": only or "all",
        "passed": passed,
        "failed": failed,
        "not_graded": results.count("error"),  # Gemini was unavailable
        "score": round(100 * passed / max(passed + failed, 1), 1),
        "newly_failing": " ".join(
            c["id"] for c in cases if c["result"] == "fail" and before.get(c["id"]) == "pass"
        ),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{row['run']}.json").write_text(json.dumps(row | {"cases": cases}, indent=2))
    history = RESULTS / "history.csv"
    is_new = not history.exists()
    with history.open("a", newline="") as file:
        writer = csv.DictWriter(file, row)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="a case id, a tag, 'agent' or 'tool'")
    parser.add_argument("--model", help="try another Gemini model")
    parser.add_argument("--label", default="", help="what you changed, for history.csv")
    args = parser.parse_args()

    seed = json.loads((HERE / "seed.json").read_text())
    cases = [json.loads(line) for line in (HERE / "golden.jsonl").read_text().splitlines()]
    if args.only:
        cases = [c for c in cases if args.only in (c["id"], c["type"], *c["tags"])]
    if not cases:
        parser.error("no case matches")

    load_dotenv(HERE.parent / ".env")
    os.environ.setdefault("GEMINI_API_KEY", "not-needed-for-tool-cases")
    with tempfile.TemporaryDirectory() as folder:
        for name in ("api.py", "meetings_server.py"):
            shutil.copy(HERE.parent / name, folder)
        for name in ("companies.json", "users.json", "rooms.json"):
            shutil.copy(HERE / "data" / name, folder)
        sys.path.insert(0, folder)
        import api  # the temporary copy

        api.MODEL = args.model or api.MODEL
        api.FALLBACK_MODEL = api.MODEL  # so a score never mixes two models
        async with api.lifespan(api.app):
            api.app.state.gemini = slow_gemini()
            results = [await run_case(api, case, seed) for case in cases]

    row = save_run(args.label, args.only, api.MODEL, results)
    print()
    for name, value in row.items():
        print(f"{name:14} {value}")
    sys.exit(1 if row["failed"] or row["not_graded"] else 0)


if __name__ == "__main__":
    asyncio.run(main())
