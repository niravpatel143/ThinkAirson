"""Run research in the background, as a GUI or bot would. Needs no model or network.

Run: python examples/background_jobs.py
"""

import sys

from thinkairson import Document, ThinkAirson
from thinkairson.jobs import JobManager

DOCUMENT = Document.from_text(
    "Hosting costs 40 dollars per month. The main risk is slow sales.", title="Offer"
)

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tw = ThinkAirson()
    jobs = JobManager()
    job = jobs.submit(
        "research",
        tw,
        lambda job_id, progress: tw.research(
            "What does hosting cost?",
            documents=[DOCUMENT],
            research_id=job_id,
            on_progress=progress,
        ),
        on_progress=lambda e: print(f"{e.completed}/{e.total} {e.stage}: {e.message}"),
    )
    print("Submitted; the program is free to do other work.")
    jobs.wait(job.id)
    print(jobs.result(job.id).answer)
    jobs.close()
