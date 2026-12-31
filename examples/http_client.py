"""Use a running thinkairson-server from any program. Standard library only.

Run: thinkairson-server
Then: python examples/http_client.py
"""

import json
import os
import sys
import time
import urllib.request

SERVER = os.environ.get("THINKAIRSON_URL", "http://127.0.0.1:8765")


def call(path, body=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("THINKAIRSON_SERVER_API_KEY"):
        headers["X-API-Key"] = key
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(SERVER + path, data, headers)  # noqa: S310
    with urllib.request.urlopen(request) as reply:  # noqa: S310
        return json.load(reply)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    document = {"title": "Offer", "text": "Hosting costs 40 dollars per month."}
    job = call("/research", {"question": "What does hosting cost?", "documents": [document]})
    while job["state"] in ("queued", "running"):
        time.sleep(0.5)
        job = call(f"/research/{job['id']}/status")
        print(job["state"], job["stage"], f"{job['completed']}/{job['total']}")
    if job["state"] != "finished":
        sys.exit(f"No result: {job['error']}")
    print(call(f"/research/{job['id']}")["answer"])
