import datetime as dt
import json
import os
import uuid
from pathlib import Path
from typing import Annotated

from filelock import FileLock
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, NaiveDatetime

# Booking rules, in minutes after midnight
OPEN, CLOSE = 9 * 60, 18 * 60
MAX_LENGTH = 2 * 60  # a booking can be shorter, but not longer

mcp = MCPServer("meetings")
DB = Path(__file__).with_name("meetings.json")
ROOMS = Path(__file__).with_name("rooms.json")  # the rooms of each company
LOCK = FileLock(f"{DB}.lock")  # only one booking change at a time

People = Annotated[int, Field(ge=1, description="Number of people attending")]
Date = Annotated[dt.date, Field(description="Date as YYYY-MM-DD, e.g. 2027-01-05")]
Time = Annotated[
    str,
    Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="Start time, 24-hour HH:MM, e.g. 15:00"),
]
EndTime = Annotated[
    str,
    Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="End time, 24-hour HH:MM, e.g. 16:00"),
]
Room = Annotated[str, Field(min_length=1, description="Room name without the word 'room', e.g. A1")]

Now = Annotated[NaiveDatetime, Field(description="The user's current local time")]


def load() -> dict:
    meetings = json.loads(DB.read_text()) if DB.exists() else {}
    for meeting in meetings.values():
        meeting.setdefault("status", "booked")  # bookings saved before status existed
    return meetings


def save(meetings: dict) -> None:
    tmp = DB.with_suffix(".tmp")
    tmp.write_text(json.dumps(meetings, indent=2))
    os.replace(tmp, DB)


def minutes(time: str) -> int:
    return int(time[:2]) * 60 + int(time[3:])


def clean_room(room: str) -> str:
    """'a1', 'A1' and 'Room A1' are all the same room."""
    return " ".join(room.upper().split()).removeprefix("ROOM ")


def check_rules(meetings: dict, new: dict, now: dt.datetime) -> None:
    if dt.datetime.fromisoformat(f"{new['date']}T{new['time']}") < now.replace(second=0, microsecond=0):
        raise ToolError("Booking a time in the past is not allowed")
    rooms = json.loads(ROOMS.read_text()).get(new["company"], [])
    if new["room"] not in map(clean_room, rooms):
        raise ToolError(f"There is no room {new['room']}. The rooms are: {', '.join(rooms)}")
    start, end = minutes(new["time"]), minutes(new["end_time"])
    if dt.date.fromisoformat(new["date"]).weekday() > 4:
        raise ToolError("Rooms are open Monday to Friday only")
    if start < OPEN or end > CLOSE:
        raise ToolError("Rooms are open 09:00 to 18:00 only")
    if end <= start:
        raise ToolError("The end time must be after the start time")
    if end - start > MAX_LENGTH:
        raise ToolError("A booking can be 2 hours at most")
    for m in meetings.values():
        if m["id"] == new["id"] or m["status"] == "cancelled":
            continue
        same_room = all(m[k] == new[k] for k in ("company", "room", "date"))
        if same_room and start < minutes(m["end_time"]) and minutes(m["time"]) < end:
            raise ToolError(f"Room {new['room']} is already booked at that time")


def get_own(meetings: dict, meeting_id: str, company: str, user: str) -> dict:
    meeting = meetings.get(meeting_id)
    if not meeting or meeting["company"] != company:
        raise ToolError("No meeting with that id")
    if meeting["created_by"] != user:
        raise ToolError(f"Only {meeting['created_by']}, who created this booking, can change or cancel it")
    if meeting["status"] == "cancelled":
        raise ToolError("This meeting is already cancelled")
    return meeting


@mcp.tool()
async def list_meetings(company: str, include_cancelled: bool = False) -> list[dict]:
    """List the company's meetings, earliest first. Cancelled ones only if the user asks for them."""
    own = [
        m for m in load().values()
        if m["company"] == company and (include_cancelled or m["status"] != "cancelled")
    ]
    return sorted(own, key=lambda m: (m["date"], m["time"]))


@mcp.tool()
async def create_meeting(
    company: str,
    user: str,
    num_people: People,
    date: Date,
    time: Time,
    end_time: EndTime,
    room: Room,
    now: Now,
) -> dict:
    """Book a room. All fields are required."""
    with LOCK:
        meetings = load()
        meeting = {
            "id": uuid.uuid4().hex[:8],
            "num_people": num_people,
            "date": date.isoformat(),
            "time": time,
            "end_time": end_time,
            "room": clean_room(room),
            "created_by": user,
            "company": company,
            "status": "booked",
        }
        check_rules(meetings, meeting, now)
        meetings[meeting["id"]] = meeting
        save(meetings)
        return meeting


@mcp.tool()
async def change_meeting(
    company: str,
    user: str,
    meeting_id: str,
    now: Now,
    num_people: People | None = None,
    date: Date | None = None,
    time: Time | None = None,
    end_time: EndTime | None = None,
    room: Room | None = None,
) -> dict:
    """Change a meeting. Pass only the fields to update. Get the id from list_meetings.

    With a new start time and no end time, the meeting keeps its length.
    """
    with LOCK:
        meetings = load()
        changes = {
            "num_people": num_people,
            "date": date.isoformat() if date else None,
            "time": time,
            "end_time": end_time,
            "room": clean_room(room) if room else None,
        }
        meeting = get_own(meetings, meeting_id, company, user)
        if time and not end_time:  # moved to a new start time: keep the same length
            end = minutes(time) + minutes(meeting["end_time"]) - minutes(meeting["time"])
            changes["end_time"] = f"{end // 60:02}:{end % 60:02}"
        meeting = meeting | {k: v for k, v in changes.items() if v is not None}
        check_rules(meetings, meeting, now)
        meetings[meeting_id] = meeting
        save(meetings)
        return meeting


@mcp.tool()
async def cancel_meeting(company: str, user: str, meeting_id: str) -> dict:
    """Cancel a meeting. It stays saved, marked as cancelled. Get the id from list_meetings."""
    with LOCK:
        meetings = load()
        meeting = get_own(meetings, meeting_id, company, user)
        meeting["status"] = "cancelled"
        save(meetings)
        return meeting


if __name__ == "__main__":
    mcp.run()