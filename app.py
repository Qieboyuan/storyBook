from __future__ import annotations

from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for

from story_service import StoryWebService


app = Flask(__name__)
service = StoryWebService()
OUTPUT_DIR = Path(service.out_dir)


@app.get("/")
def cover():
    stories = service.list_recent_stories(limit=8)
    latest = stories[0] if stories else None
    return render_template("cover.html", latest=latest, stories=stories)


@app.post("/generate")
def generate():
    brief = request.form.get("brief", "").strip()
    if not brief:
        return redirect(url_for("cover"))
    manifest = service.generate_story_package(brief)
    return redirect(url_for("story_page", story_id=manifest["story_id"]))


@app.get("/story/<story_id>")
def story_page(story_id: str):
    manifest = service.load_manifest(story_id)
    return render_template("story.html", story=manifest)


@app.get("/scenes/<story_id>")
def scenes_page(story_id: str):
    manifest = service.ensure_scenes_assets(story_id)
    return render_template("scenes.html", story=manifest)


@app.get("/video/<story_id>")
def video_page(story_id: str):
    manifest = service.ensure_video_asset(story_id)
    return render_template("video.html", story=manifest)


@app.get("/media/<path:asset_path>")
def media(asset_path: str):
    file_path = (OUTPUT_DIR / asset_path).resolve()
    try:
        file_path.relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        abort(404)
    if not file_path.exists() or not file_path.is_file():
        abort(404)
    return send_from_directory(file_path.parent, file_path.name)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
