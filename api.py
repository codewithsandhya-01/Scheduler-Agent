import asyncio
import copy
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx2
import uvicorn
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import errors, types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, NaiveDatetime

from dotenv import load_dotenv

import meetings_server

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.1-flash-lite"  # used when MODEL fails
FOLDER = Path(__file__).parent
REQUESTS = FOLDER / "requests.json"
STARTING = FOLDER / "starting_meetings.json"  # the bookings that /reset restores
FIELDS = ("num_people", "date", "time", "end_time", "room")  # values that must come from the user

Text = Annotated[str, Field(min_length=1)]


class AgentRequest(BaseModel):
    request_id: Text  # new for every message; the same request_id returns the first answer again
    company: Text
    user: Text
    now: NaiveDatetime  # the user's current local time, e.g. 2026-12-30T12:59
    message: Text


class AgentResponse(BaseModel):
    status: Literal["done", "needs_information", "refused"]
    reply: str
    booking: dict | None = None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


answers: dict[str, dict] = read_json(REQUESTS)  # finished requests
running: dict[str, asyncio.Task] = {}  # requests being handled right now
pending: dict[tuple, list] = {}  # conversations waiting for the user's answer


def save_answer(key: str, answer: AgentResponse) -> None:
    answers[key] = answer.model_dump()
    write_answers()


def write_answers() -> None:
    tmp = REQUESTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(answers, indent=2), encoding="utf-8")
    os.replace(tmp, REQUESTS)


def find_company(company: str, user: str) -> str | None:
    """The company's name as we store it ('alder' gives 'Alder'), if the user works there."""
    companies = read_json(FOLDER / "companies.json")
    for u in read_json(FOLDER / "users.json").values():
        name = companies[u["company_id"]]["name"]
        if u["name"] == user and name.lower() == company.strip().lower():
            return name
    return None


# Gemini must call this tool to end its turn, so we always get a status and a reply.
FINISH = types.FunctionDeclaration(
    name="finish",
    description="Send the final answer to the user. Call it alone, after all other tools.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["done", "needs_information", "refused"]},
            "reply": {"type": "string", "description": "Short message for the user"},
        },
        "required": ["status", "reply"],
    },
)


def instructions(req: AgentRequest) -> str:
    rooms = ", ".join(read_json(FOLDER / "rooms.json").get(req.company, []))
    return f"""You are a scheduler agent that manages room bookings for {req.user} from {req.company}.
The user's current local time is {req.now:%A, %Y-%m-%d %H:%M}.
The rooms of {req.company} are: {rooms}. List these names when you ask for a room.
- Use the tools for every request. Never make up meetings.
- The tools check the booking rules. If a tool returns an error, explain it to the user.
- Before changing or cancelling, call list_meetings to find the id.
- Ask for everything that is missing or unclear, including am or pm.
  In quotes, copy the user's exact words for each value.
- If the latest message starts a new request, do not reuse values from the older one.
- End every turn by calling finish with one of these statuses:
  done: you did what the user asked, or answered their question about meetings.
  needs_information: something is missing or unclear, several meetings match, or the user
  needs to pick another room or time. Ask the user in the reply.
  refused: the request is not about meetings, or a tool says it is not allowed."""


def declaration(tool) -> types.FunctionDeclaration:
    """Describe an MCP tool to Gemini: hide company, user and now, and ask for quotes."""
    schema = copy.deepcopy(tool.input_schema)
    for field in ("company", "user", "now"):
        schema["properties"].pop(field, None)
        if field in schema.get("required", []):
            schema["required"].remove(field)
    if "room" in schema["properties"]:
        schema["properties"]["quotes"] = {
            "type": "object",
            "description": "For each value you pass, the user's exact words it comes from",
            "properties": {f: {"type": "string"} for f in FIELDS},
        }
        schema["required"].append("quotes")
    return types.FunctionDeclaration(
        name=tool.name, description=tool.description, parameters_json_schema=schema
    )


def said(words: str, user_text: str) -> bool:
    words = " ".join(str(words or "").lower().split())
    text = " ".join(user_text.lower().split())
    return bool(words) and re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text) is not None


def not_from_user(name: str, args: dict, user_text: str) -> list[str]:
    """Fields that are missing, or that the user never gave."""
    quotes = args.pop("quotes", None) or {}
    bad = []
    for field in FIELDS:
        value = args.get(field)
        if value is None:
            if name == "create_meeting":
                bad.append(field)
        elif not said(quotes.get(field), user_text):
            bad.append(field)
        elif field == "room" and not said(re.sub(r"(?i)^room\s+", "", value.strip()), user_text):
            bad.append(field)
    return bad


async def run_tool(session, req: AgentRequest, name: str, args: dict, user_text: str):
    """Run one MCP tool as this user. Returns (result for Gemini, booking)."""
    args = dict(args)
    if name != "list_meetings":
        if bad := not_from_user(name, args, user_text):
            return {"error": f"The user did not give: {', '.join(bad)}. Ask, do not guess."}, None
        args["user"] = req.user
        if name != "cancel_meeting":
            args["now"] = req.now.isoformat()  # to reject slots in the past
    args["company"] = req.company  # always from the request, never from Gemini

    result = await session.call_tool(name, args)
    if result.is_error:
        return {"error": result.content[0].text}, None
    if name == "list_meetings":
        return {"result": result.structured_content["result"]}, None
    booking = json.loads(result.content[0].text)
    return {"result": booking}, booking


async def ask_agent(req: AgentRequest, key: str) -> AgentResponse:
    person = (req.company, req.user)
    past = pending.get(person, []) + [types.UserContent(req.message)]
    user_text = "\n".join(c.parts[0].text for c in past if c.role == "user")
    contents = list(past)
    booking = None
    failed = False
    config = types.GenerateContentConfig(
        system_instruction=instructions(req),
        tools=[types.Tool(function_declarations=app.state.tools)],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="ANY")
        ),
    )

    models = [MODEL, FALLBACK_MODEL]
    for _ in range(10):  # at most 10 steps per request
        while True:
            try:
                response = await app.state.gemini.aio.models.generate_content(
                    model=models[0], contents=contents, config=config
                )
                break
            except (errors.APIError, httpx2.HTTPError) as e:
                print(f"{models[0]} failed: {e!r}")
                if len(models) == 1:
                    raise HTTPException(502, "Gemini error: all models failed, please try again later")
                models.pop(0)  # use the fallback for the rest of this request
        calls = response.function_calls or []
        if not calls:
            raise HTTPException(502, "Gemini returned no answer")

        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            args = call.args or {}
            if call.name == "finish":
                if len(calls) > 1:
                    output = {"error": "Call finish alone, after the other tools"}
                elif args.get("status") == "done" and failed and not booking:
                    output = {"error": "Nothing was booked or changed, so the status is not done"}
                else:
                    answer = AgentResponse(**args, booking=booking)
                    if answer.status == "needs_information":
                        pending[person] = past + [types.ModelContent(answer.reply)]
                    else:
                        pending.pop(person, None)
                    return answer
            elif booking and call.name != "list_meetings":
                output = {"error": "Only one change per message. Tell the user to send the rest."}
            else:
                output, changed = await run_tool(
                    app.state.session, req, call.name, args, user_text
                )
                if changed:
                    booking = changed
                    # Saved at once, so a retry can never repeat the change
                    action = call.name.split("_")[0]
                    save_answer(key, AgentResponse(
                        status="done", reply=f"Your {action} request was completed.", booking=booking
                    ))
                elif call.name != "list_meetings":
                    failed = True
            parts.append(types.Part(function_response=types.FunctionResponse(
                id=call.id, name=call.name, response=output
            )))
        contents.append(types.UserContent(parts))

    raise HTTPException(502, "The agent took too many steps")


async def handle(req: AgentRequest, key: str) -> AgentResponse:
    try:
        answer = await ask_agent(req, key)
    except Exception:
        if key not in answers:
            raise  # nothing was changed, so the same request_id can be tried again
        pending.pop((req.company, req.user), None)
        return AgentResponse(**answers[key])
    save_answer(key, answer)
    return answer


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Reads the GEMINI_API_KEY environment variable. Few retries, so the fallback starts soon.
    app.state.gemini = genai.Client(http_options=types.HttpOptions(
        timeout=20_000,  # ms per attempt
        retry_options=types.HttpRetryOptions(attempts=2),
    ))
    server = StdioServerParameters(
        command=sys.executable, args=[str(FOLDER / "meetings_server.py")]
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            app.state.session = session
            app.state.tools = [declaration(t) for t in tools] + [FINISH]
            yield


app = FastAPI(title="Scheduler agent", lifespan=lifespan)


@app.post("/chat")
async def chat(req: AgentRequest) -> AgentResponse:
    company = find_company(req.company, req.user)
    if not company:
        return AgentResponse(status="refused", reply="Unknown user or company.")
    req = req.model_copy(update={"company": company})  # one spelling from here on
    key = json.dumps([req.company, req.user, req.request_id])
    if key in answers and key not in running:
        return AgentResponse(**answers[key])
    if key not in running:
        running[key] = asyncio.create_task(handle(req, key))
        running[key].add_done_callback(lambda _: running.pop(key, None))
    return await asyncio.shield(running[key])  # duplicates wait for the first one


@app.post("/reset")
async def reset() -> dict:
    """Restore the starting bookings and forget all conversations and saved answers."""
    starting = json.loads(STARTING.read_text(encoding="utf-8"))
    while running:  # let current requests finish, so none can book after the reset
        await asyncio.gather(*running.values(), return_exceptions=True)
    with meetings_server.LOCK:
        meetings_server.save(starting)
    pending.clear()
    answers.clear()
    write_answers()
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)