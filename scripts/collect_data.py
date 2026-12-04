import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests

import settings

session = requests.Session()


def get_comments(params: dict, retries: int = settings.REQUEST_RETRIES):

    for attempt in range(retries):
        try:
            response = session.get(
                settings.COMMENT_URL, params=params, timeout=settings.REQUEST_TIMEOUT
            )

            response.raise_for_status()

            return response.json()["data"]

        except requests.RequestException as e:
            print(f"Attempt {attempt + 1}/{retries} failed: {e}")

            if e.response is not None:
                print(e.response.text)

            if attempt < retries - 1:
                time.sleep(settings.RETRY_DELAY)

    print(f"Skipping failed interval: {params['after']}")

    return []


def collect_daily_comments(subreddit: str, date: str):
    start = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC)

    all_comments = []

    for hour in range(24):
        after = start + timedelta(hours=hour)
        before = after + timedelta(hours=1)

        params = {
            "subreddit": subreddit,
            "after": int(after.timestamp()),
            "before": int(before.timestamp()),
            "limit": settings.API_LIMIT,
            "sort": settings.API_SORT,
            "fields": settings.API_FIELDS,
        }

        comments = get_comments(params)
        all_comments.extend(comments)

        print(f"{date} | {hour:02}:00 | {len(comments)} comments")

    return all_comments


def collect_range_comments(subreddit: str, start_date: str, end_date: str):
    current = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    while current <= end:
        yield collect_daily_comments(
            subreddit=subreddit, date=current.strftime("%Y-%m-%d")
        )

        current += timedelta(days=1)


def save_comments(comments: list, file_path: str | Path):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        for comment in comments:
            file.write(json.dumps(comment, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    for comments in collect_range_comments(
        subreddit=settings.SUBREDDIT,
        start_date=settings.START_DATE,
        end_date=settings.END_DATE,
    ):
        save_comments(comments, settings.RAW_FILE)
