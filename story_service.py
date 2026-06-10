from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from create_picture import PictureAgent
from create_video import VideoAgent
from main import NarrationAgent, StoryAgent, ensure_output_dir, extract_title, load_config, slugify


class StoryWebService:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.out_dir = ensure_output_dir(self.cfg)
        self.story_agent = StoryAgent(config_path)
        self.picture_agent = PictureAgent(config_path)
        self.narration_agent = NarrationAgent(config_path)
        self.video_agent = VideoAgent(config_path)

    def _make_story_id(self, title: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{ts}_{slugify(title)}"

    def _story_dir(self, story_id: str) -> Path:
        path = self.out_dir / story_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _build_story_sections(self, story_text: str) -> list[dict]:
        sections = []
        current_heading = None
        buffer: list[str] = []

        for raw_line in story_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("【") and line.endswith("】"):
                if current_heading and buffer:
                    sections.append({
                        "heading": current_heading,
                        "content": "\n\n".join(buffer).strip(),
                    })
                current_heading = line.strip("【】")
                buffer = []
            else:
                buffer.append(line)

        if current_heading and buffer:
            sections.append({
                "heading": current_heading,
                "content": "\n\n".join(buffer).strip(),
            })
        return sections

    def _manifest_path(self, story_id: str) -> Path:
        return self.out_dir / story_id / "manifest.json"

    def _build_scene_cards(self, story_id: str) -> list[dict]:
        story_dir = self._story_dir(story_id)
        scenes_path = story_dir / "scenes.json"
        scenes = json.loads(scenes_path.read_text(encoding="utf-8")) if scenes_path.exists() else []
        cards = []
        for scene in scenes:
            idx = scene["scene_index"]
            image_path = story_dir / f"img_{idx:02d}.png"
            cards.append({
                "scene_index": idx,
                "scene_summary": scene.get("scene_summary", ""),
                "narration_text": scene.get("narration_text", ""),
                "image_path": str(image_path.relative_to(self.out_dir)).replace("\\", "/") if image_path.exists() else None,
            })
        return cards

    def _save_manifest(self, manifest: dict) -> dict:
        manifest_path = self._manifest_path(manifest["story_id"])
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    def generate_story_package(self, brief: str) -> dict:
        story_text = self.story_agent.expand_story(brief)
        title = extract_title(story_text)
        story_id = self._make_story_id(title)
        story_dir = self._story_dir(story_id)

        story_path = story_dir / "story.txt"
        story_path.write_text(story_text, encoding="utf-8")

        manifest = {
            "story_id": story_id,
            "title": title,
            "brief": brief,
            "story_text": story_text,
            "sections": self._build_story_sections(story_text),
            "story_path": str(story_path.relative_to(self.out_dir)).replace("\\", "/"),
            "audio_path": None,
            "video_path": None,
            "scenes": [],
        }
        return self._save_manifest(manifest)

    def ensure_scenes_assets(self, story_id: str) -> dict:
        manifest = self.load_manifest(story_id)
        story_dir = self._story_dir(story_id)
        story_text = manifest["story_text"]

        scenes_path = story_dir / "scenes.json"
        if not scenes_path.exists():
            self.picture_agent.generate_for_story(story_text, stem=story_id)

        audio_path = story_dir / "full.mp3"
        if not audio_path.exists():
            full_audio_src = self.narration_agent.narrate_text(story_text, stem=story_id)
            audio_ext = full_audio_src.suffix or ".mp3"
            audio_path = story_dir / f"full{audio_ext}"
            if full_audio_src.resolve() != audio_path.resolve():
                shutil.move(str(full_audio_src), str(audio_path))

        manifest["audio_path"] = str(audio_path.relative_to(self.out_dir)).replace("\\", "/") if audio_path.exists() else None
        manifest["scenes"] = self._build_scene_cards(story_id)
        return self._save_manifest(manifest)

    def ensure_video_asset(self, story_id: str) -> dict:
        manifest = self.ensure_scenes_assets(story_id)
        story_dir = self._story_dir(story_id)
        video_path = story_dir / "final.mp4"
        if not video_path.exists():
            self.video_agent.assemble(story_dir, output_path=video_path)
        manifest["video_path"] = str(video_path.relative_to(self.out_dir)).replace("\\", "/") if video_path.exists() else None
        return self._save_manifest(manifest)

    def load_manifest(self, story_id: str) -> dict:
        manifest_path = self._manifest_path(story_id)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Story manifest not found: {story_id}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def list_recent_stories(self, limit: int = 10) -> list[dict]:
        manifests = []
        for path in sorted(self.out_dir.glob("*/manifest.json"), reverse=True):
            try:
                manifests.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            if len(manifests) >= limit:
                break
        return manifests
