"""
create_video.py — 故事视频合成 Agent

对齐逻辑：
  - 读取 scenes.json（由 create_picture.py 生成）
  - 每个场景的 narration_text 按字数拆成多个字幕块，每块单独 TTS
  - 同一场景所有字幕块共用同一张背景图，图片连续展示
  - 字幕块时长 = 该块音频时长，画面、配音、字幕三者精确同步
  - 所有片段串联 → 配音和画面同步结束的完整 mp4
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from moviepy import AudioFileClip, CompositeVideoClip, ImageClip, concatenate_videoclips
from openai import OpenAI
from PIL import Image


# ── 配置 ──────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_client(cfg: dict) -> OpenAI:
    oa = cfg["openai"]
    return OpenAI(base_url=oa["base_url"], api_key=oa["api_key"])


# ── 场景 TTS ──────────────────────────────────────────────────────────────────

def tts_scene(text: str, dest: Path, client: OpenAI, cfg: dict) -> Path:
    """对单段文本调用 TTS，保存为音频文件，返回路径。"""
    t = cfg.get("tts", {})
    with client.audio.speech.with_streaming_response.create(
        input=text,
        model=t.get("model", "tts-1"),
        voice=t.get("voice", "nova"),
        speed=t.get("speed", 1.0),
        response_format=t.get("output_format", "mp3"),
    ) as resp:
        resp.stream_to_file(dest)
    return dest


# ── 字幕分块 ──────────────────────────────────────────────────────────────────

def split_into_chunks(text: str, max_chars: int) -> list[str]:
    """
    将长文本按句子边界拆成不超过 max_chars 字的字幕块。
    优先在句号/问号/感叹号处断开，保证每块语义完整。
    """
    # 按句子切割，断点：中文句末标点
    sentences = re.split(r"[。！？…」’”]", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + len(sent) <= max_chars:
            current += sent
        else:
            chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


# ── 字幕渲染 ──────────────────────────────────────────────────────────────────

def wrap_text(text: str, max_chars: int) -> str:
    lines = []
    for line in text.splitlines():
        while len(line) > max_chars:
            lines.append(line[:max_chars])
            line = line[max_chars:]
        if line:
            lines.append(line)
    return "\n".join(lines)


def make_subtitle_image(text: str, width: int, height: int, vcfg: dict) -> np.ndarray:
    """PIL 渲染半透明字幕条，返回 RGBA numpy 数组。"""
    from PIL import ImageDraw, ImageFont

    font_path = vcfg.get("font_path", "")
    font_size = vcfg.get("font_size", 36)
    text_color = tuple(vcfg.get("text_color", [255, 255, 255]))
    bg_color = tuple(vcfg.get("subtitle_bg", [0, 0, 0, 160]))
    max_chars = vcfg.get("subtitle_chars_per_line", 22)

    wrapped = wrap_text(text, max_chars)

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(draw)

    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    bbox = d.multiline_textbbox((0, 0), wrapped, font=font, spacing=8)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 16
    box_w, box_h = tw + pad * 2, th + pad * 2
    box_x = (width - box_w) // 2
    box_y = height - box_h - int(height * 0.06)

    d.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=10, fill=bg_color)
    d.multiline_text((box_x + pad, box_y + pad), wrapped, font=font,
                     fill=text_color, spacing=8, align="center")

    return np.array(Image.alpha_composite(img, draw))


# ── 片段构建 ──────────────────────────────────────────────────────────────────

def load_canvas(img_path: Path | None, w: int, h: int) -> np.ndarray:
    """加载图片并做 letterbox 适配，返回 RGB numpy 数组。"""
    if img_path and img_path.exists():
        pil_img = Image.open(img_path).convert("RGB")
        pil_img.thumbnail((w, h), Image.LANCZOS)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(pil_img, ((w - pil_img.width) // 2, (h - pil_img.height) // 2))
    else:
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
    return np.array(canvas)


def build_chunk_clip(canvas_arr: np.ndarray, subtitle_text: str,
                     audio_path: Path, vcfg: dict) -> CompositeVideoClip:
    """同一背景图 + 一段字幕 + 对应音频 → 一个字幕块片段。"""
    w, h = canvas_arr.shape[1], canvas_arr.shape[0]
    audio = AudioFileClip(str(audio_path))
    duration = audio.duration

    base = ImageClip(canvas_arr, duration=duration)
    subtitle = ImageClip(make_subtitle_image(subtitle_text, w, h, vcfg), duration=duration)

    clip = CompositeVideoClip([base, subtitle], size=(w, h))
    clip = clip.with_audio(audio)
    return clip


# ── 主类 ──────────────────────────────────────────────────────────────────────

class VideoAgent:
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self.vcfg = self.cfg.get("video", {})
        self.client = build_client(self.cfg)

    def assemble(self, img_dir: str | Path, output_path: str | Path | None = None) -> Path:
        """
        从 img_dir 读取 scenes.json + img_xx.png，
        每个场景按字数拆成多个字幕块分别 TTS，共用同一背景图，精确对齐后合成视频。
        """
        img_dir = Path(img_dir)
        scenes_json = img_dir / "scenes.json"
        if not scenes_json.exists():
            raise FileNotFoundError(f"找不到 {scenes_json}，请先运行 create_picture.py 生成场景数据")

        scenes = json.loads(scenes_json.read_text(encoding="utf-8"))
        audio_dir = img_dir / "audio"
        audio_dir.mkdir(exist_ok=True)

        w, h = self.vcfg.get("resolution", [1280, 720])
        # 每个字幕块最多显示的字数，由每行字数 × 最大行数决定
        chars_per_line = self.vcfg.get("subtitle_chars_per_line", 22)
        max_lines = self.vcfg.get("subtitle_max_lines", 2)
        chunk_max_chars = chars_per_line * max_lines

        fmt = self.cfg.get("tts", {}).get("output_format", "mp3")

        print(f"\n共 {len(scenes)} 个场景，开始拆块配音...\n")

        all_clips = []
        for scene in scenes:
            idx = scene["scene_index"]
            summary = scene["scene_summary"]
            narration = scene.get("narration_text", summary)
            img_path = img_dir / f"img_{idx:02d}.png"

            if not img_path.exists():
                print(f"  [跳过] 场景 {idx} 图片不存在: {img_path}")
                continue

            chunks = split_into_chunks(narration, chunk_max_chars)
            print(f"  [{idx}/{len(scenes)}] {summary}  →  {len(chunks)} 个字幕块")

            canvas_arr = load_canvas(img_path, w, h)

            for ci, chunk in enumerate(chunks, 1):
                audio_path = audio_dir / f"scene_{idx:02d}_chunk_{ci:02d}.{fmt}"
                tts_scene(chunk, audio_path, self.client, self.cfg)
                dur = AudioFileClip(str(audio_path)).duration
                print(f"         [{ci}/{len(chunks)}] {len(chunk)}字  {dur:.1f}s  {chunk[:20]}…" if len(chunk) > 20 else f"         [{ci}/{len(chunks)}] {len(chunk)}字  {dur:.1f}s  {chunk}")
                clip = build_chunk_clip(canvas_arr, chunk, audio_path, self.vcfg)
                all_clips.append(clip)

        if not all_clips:
            raise RuntimeError("没有有效片段，无法合成视频")

        total_chunks = len(all_clips)
        print(f"\n合并 {total_chunks} 个字幕块片段...")
        video = concatenate_videoclips(all_clips, method="compose")

        if output_path is None:
            out_dir = Path(self.cfg.get("output", {}).get("dir", "output"))
            output_path = out_dir / (img_dir.name + ".mp4")

        output_path = Path(output_path)
        fps = self.vcfg.get("fps", 24)
        print(f"正在导出: {output_path}  总时长={video.duration:.1f}s  fps={fps}")
        video.write_videofile(
            str(output_path),
            fps=fps,
            codec=self.vcfg.get("codec", "libx264"),
            audio_codec="aac",
            logger=None,
        )
        print(f"[视频已保存] {output_path}")
        return output_path

    def assemble_from_stem(self, stem: str) -> Path:
        """根据 stem 推断 img_dir 路径。"""
        out_dir = Path(self.cfg.get("output", {}).get("dir", "output"))
        return self.assemble(out_dir / stem)


# ── 入口 ──────────────────────────────────────────────────────────────────────

USAGE = """
用法:
  python create_video.py --stem <故事stem>
  python create_video.py --imgs <配图目录路径>

示例:
  python create_video.py --stem 20260527_162709_穿越黑森林的小红帽
  python create_video.py --imgs output/20260527_162709_穿越黑森林的小红帽/
"""


def main():
    args = sys.argv[1:]
    if not args:
        print(USAGE)
        sys.exit(1)

    agent = VideoAgent()

    if "--stem" in args:
        stem = args[args.index("--stem") + 1]
        agent.assemble_from_stem(stem)
    elif "--imgs" in args:
        imgs = args[args.index("--imgs") + 1]
        agent.assemble(imgs)
    else:
        print(USAGE)
        sys.exit(1)


if __name__ == "__main__":
    main()
