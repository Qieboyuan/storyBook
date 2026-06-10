"""
create_picture.py — 故事配图 Agent

流程：
  1. 接收故事全文（字符串或 .txt 文件路径）
  2. 调用 GPT 分析故事，自动拆分场景并生成每个场景的英文绘图 prompt
  3. 调用 DALL-E 依次生成图片，下载保存到 output/<故事stem>/img_01.png …
  4. 返回所有图片路径列表
"""

import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import yaml
from openai import OpenAI, RateLimitError


# ── 配置 ──────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_client(cfg: dict) -> OpenAI:
    oa = cfg["openai"]
    return OpenAI(base_url=oa["base_url"], api_key=oa["api_key"])


# ── 场景拆分 ──────────────────────────────────────────────────────────────────

SCENE_SPLIT_PROMPT = """你是一位专业的分镜师，擅长将故事拆分成适合绘制插图的独立场景。

任务：
1. 阅读以下故事文本
2. 将故事划分为 {max_scenes} 个场景（不足则按实际数量），每个场景覆盖原文中连续的一段情节
3. 为每个场景提供：
   a. scene_summary：场景的一句中文描述
   b. narration_text：该场景对应的原文旁白（直接从原文中摘取，保持原文语句完整，不要改写）
   c. image_prompt：英文绘图 prompt，要求：
      - 描述画面主体、环境、光线、情绪氛围
      - 风格统一：{art_style}
      - 不超过 120 个英文单词
      - 禁止出现人名、对话文字

要求：所有场景的 narration_text 拼接后必须覆盖故事全文，不能遗漏任何情节。

严格按以下 JSON 格式输出，不要有任何额外文字：
[
  {{
    "scene_index": 1,
    "scene_summary": "场景的一句中文描述",
    "narration_text": "该场景对应的原文旁白内容",
    "image_prompt": "English image generation prompt here"
  }},
  ...
]

故事内容：
{story_text}
"""


def extract_scenes(story_text: str, cfg: dict, client: OpenAI) -> list[dict]:
    """调用 GPT 拆分故事场景，返回场景列表。"""
    img_cfg = cfg.get("image", {})
    max_scenes = img_cfg.get("max_scenes", 6)
    art_style = img_cfg.get("art_style", "children's book illustration, warm colors, soft lighting")

    # 去掉格式标记，只保留故事正文
    clean_text = re.sub(r"【.+?】", "", story_text).strip()

    prompt = SCENE_SPLIT_PROMPT.format(
        max_scenes=max_scenes,
        art_style=art_style,
        story_text=clean_text,
    )

    oa = cfg["openai"]
    response = client.chat.completions.create(
        model=oa.get("model", "gpt-4o"),
        temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.choices[0].message.content.strip()

    # 容错：提取 JSON 数组部分
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        raise ValueError(f"GPT 未返回有效 JSON，原始内容：\n{raw}")

    scenes = json.loads(match.group())
    return scenes


# ── 图片生成 ──────────────────────────────────────────────────────────────────

def generate_image(prompt: str, cfg: dict, client: OpenAI) -> bytes:
    """调用图片模型生成图片，429 时指数退避重试，返回图片二进制内容。"""
    img_cfg = cfg.get("image", {})
    model = img_cfg.get("model", "gpt-image-1")
    max_retries = img_cfg.get("max_retries", 5)
    retry_delay = img_cfg.get("retry_delay", 10)

    kwargs = dict(
        model=model,
        prompt=prompt,
        size=img_cfg.get("size", "1024x1024"),
        quality=img_cfg.get("quality", "medium"),
        n=1,
    )
    if model.startswith("dall-e"):
        kwargs["style"] = img_cfg.get("style", "vivid")
        kwargs["response_format"] = "url"

    for attempt in range(1, max_retries + 1):
        try:
            response = client.images.generate(**kwargs)
            item = response.data[0]
            # gpt-image-1 返回 b64_json，dall-e 返回 url
            if getattr(item, "b64_json", None):
                import base64
                return base64.b64decode(item.b64_json)
            with urllib.request.urlopen(item.url) as r:
                return r.read()
        except RateLimitError:
            if attempt == max_retries:
                raise
            wait = retry_delay * (2 ** (attempt - 1))
            print(f"       [限流 429] 第 {attempt}/{max_retries} 次重试，等待 {wait}s...")
            time.sleep(wait)


def save_image(data: bytes, dest: Path) -> Path:
    dest.write_bytes(data)
    return dest


# ── 输出目录 ──────────────────────────────────────────────────────────────────

def make_image_dir(cfg: dict, stem: str) -> Path:
    """在 output/<stem>/ 下创建图片子目录。"""
    base = Path(cfg.get("output", {}).get("dir", "output"))
    img_dir = base / stem
    img_dir.mkdir(parents=True, exist_ok=True)
    return img_dir


# ── 主类 ──────────────────────────────────────────────────────────────────────

class PictureAgent:
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self.client = build_client(self.cfg)

    def generate_for_story(self, story_text: str, stem: str = "") -> list[Path]:
        """
        接收故事全文，自动拆场景、生成配图，返回所有本地图片路径。
        同时将场景信息保存为 scenes.json，供 create_video.py 对齐使用。
        """
        if not stem:
            stem = datetime.now().strftime("%Y%m%d_%H%M%S")

        img_dir = make_image_dir(self.cfg, stem)

        print(f"\n正在分析故事场景...")
        scenes = extract_scenes(story_text, self.cfg, self.client)
        print(f"识别到 {len(scenes)} 个场景\n")

        # 保存场景数据供视频合成使用
        scenes_json = img_dir / "scenes.json"
        scenes_json.write_text(json.dumps(scenes, ensure_ascii=False, indent=2), encoding="utf-8")

        paths = []
        for scene in scenes:
            idx = scene["scene_index"]
            summary = scene["scene_summary"]
            prompt = scene["image_prompt"]

            print(f"[{idx}/{len(scenes)}] {summary}")
            print(f"       Prompt: {prompt[:80]}...")

            try:
                data = generate_image(prompt, self.cfg, self.client)
                dest = img_dir / f"img_{idx:02d}.png"
                save_image(data, dest)
                print(f"       已保存: {dest}")
                paths.append(dest)
            except Exception as e:
                print(f"       生成失败: {e}")

            # 每张图之间间隔，避免连续请求触发限流
            interval = self.cfg.get("image", {}).get("request_interval", 3)
            if idx < len(scenes) and interval > 0:
                time.sleep(interval)

        print(f"\n配图完成，共 {len(paths)} 张，保存于: {img_dir}\n")
        return paths

    def generate_from_file(self, txt_path: str) -> list[Path]:
        """从已保存的故事文本文件生成配图。"""
        path = Path(txt_path)
        story_text = path.read_text(encoding="utf-8")
        return self.generate_for_story(story_text, stem=path.stem)


# ── 入口 ──────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  python create_picture.py <故事文本文件路径>")
        print("  python create_picture.py --text '故事文本内容'")
        sys.exit(1)

    agent = PictureAgent()

    if sys.argv[1] == "--text":
        story_text = " ".join(sys.argv[2:])
        agent.generate_for_story(story_text)
    else:
        agent.generate_from_file(sys.argv[1])


if __name__ == "__main__":
    main()
