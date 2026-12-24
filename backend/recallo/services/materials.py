"""YouTube videos to study a topic with."""
import html
import logging
from urllib.parse import quote_plus

import requests

from .exams import owned_topic
from .limits import use_ai

log = logging.getLogger(__name__)
VIDEOS = 4
# Free YouTube search allows 100 lookups a day, so what is found is saved with the topic.


def search_links(title: str) -> list:
    """Links that always work, with or without an API key."""
    return [
        {"label": label, "url": f"https://www.youtube.com/results?search_query={quote_plus(f'{title} {words}')}"}
        for label, words in (("Explanations", "explained"), ("Worked examples", "examples"),
                             ("Quick revision", "revision"))
    ]


def find_videos(settings, title: str) -> list:
    """Return up to VIDEOS matches, or an empty list if YouTube cannot be asked right now."""
    try:
        response = requests.get(f"{settings.youtube_base_url}/search", timeout=15, params={
            "key": settings.youtube_api_key, "part": "snippet", "type": "video", "safeSearch": "strict",
            "videoEmbeddable": "true", "maxResults": VIDEOS, "q": f"{title} explained"})
        response.raise_for_status()
        items = response.json().get("items", [])
    except (requests.RequestException, ValueError) as error:
        # Never log the error itself: its text holds the URL with the key.
        status = getattr(getattr(error, "response", None), "status_code", None)
        log.warning("YouTube search failed: %s %s", type(error).__name__, status or "")
        return []
    videos = []
    for item in items:
        video_id, snippet = item.get("id", {}).get("videoId"), item.get("snippet", {})
        if video_id and snippet.get("title"):
            videos.append({"id": video_id, "title": html.unescape(snippet["title"]),
                           "channel": html.unescape(snippet.get("channelTitle", ""))})
    return videos


def study_materials(app, user, topic_id: str) -> dict:
    topic = owned_topic(app, user.id, topic_id)
    videos = []
    if app.settings.youtube_api_key:
        row = app.db.table("topics").select("study_materials").eq("topic_id", topic_id).execute().data[0]
        saved = row["study_materials"] or {}
        # A renamed topic is looked up again.
        if saved.get("title") == topic["title"]:
            videos = saved["videos"]
        else:
            use_ai(user)
            videos = find_videos(app.settings, topic["title"])
            if videos:
                app.db.table("topics").update({"study_materials": {"title": topic["title"], "videos": videos}}) \
                    .eq("topic_id", topic_id).execute()
    return {"videos": videos, "searches": search_links(topic["title"])}
