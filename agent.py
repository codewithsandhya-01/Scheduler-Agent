"""Chat with the scheduler agent in the terminal. Start api.py first."""
import uuid
from datetime import datetime

import httpx2

URL = "http://127.0.0.1:8000/agent"

company = input("Company: ").strip()
user = input("Your name: ").strip()
print("Type 'exit' to stop.")

while (text := input("\nYou: ").strip()) != "exit":
    if not text:
        continue
    response = httpx2.post(URL, timeout=120, json={
        "req_id": uuid.uuid4().hex,
        "company": company,
        "user": user,
        "date_time": datetime.now().strftime("%Y-%m-%dT%H:%M"),
        "message": text,
    })
    answer = response.json()
    if response.is_success:
        print(f"Agent ({answer['status']}):", answer["reply"])
    else:
        print("Error:", answer["detail"])