import re
import sys
import yaml
from pathlib import Path
from datetime import datetime
from openai import OpenAI

from create_picture import PictureAgent
from create_video import VideoAgent


# ── 配置 ──────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_client(cfg: dict) -> OpenAI:
    oa = cfg["openai"]
    return OpenAI(base_url=oa["base_url"], api_key=oa["api_key"])


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def slugify(text: str, max_len: int = 20) -> str:
    """从标题提取安全文件名。"""
    text = re.sub(r"[^\w一-鿿]+", "_", text).strip("_")
    return text[:max_len]


def ensure_output_dir(cfg: dict) -> Path:
    out = Path(cfg.get("output", {}).get("dir", "output"))
    out.mkdir(parents=True, exist_ok=True)
    return out


def extract_title(story_text: str) -> str:
    """从故事正文提取标题，找不到则返回时间戳。"""
    m = re.search(r"【故事标题】\s*\n(.+)", story_text)
    if m:
        return m.group(1).strip()
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_text(story_text: str, out_dir: Path, title: str) -> Path:
    slug = slugify(title)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{ts}_{slug}.txt"
    path.write_text(story_text, encoding="utf-8")
    print(f"[故事已保存] {path}")
    return path


# ── 故事 Agent ─────────────────────────────────────────────────────────────────

class StoryAgent:
    SYSTEM_PROMPT = """你是一位专业的故事创作大师，擅长将简单的故事素材扩展成引人入胜的高质量故事。

你的创作风格：
- 语言生动优美，富有画面感
- 人物形象鲜明，情感真实饱满
- 情节跌宕起伏，有张有弛
- 结构清晰，有开头、发展、高潮、结局
- 适当加入细节描写，让读者身临其境

请严格按如下格式输出，不要多余内容：

【故事标题】
（一个吸引人的标题）

【正文】
（完整故事内容）

【故事寓意】
（一两句点睛之言）"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.client = build_client(self.cfg)
        self.out_dir = ensure_output_dir(self.cfg)

    def expand_story(self, brief: str) -> str:
        oa = self.cfg["openai"]
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"请根据以下故事素材，创作一个高质量的完整故事：\n\n{brief}"},
        ]

        print("\n" + "=" * 50)
        print("正在生成故事，请稍候...\n")

        response = self.client.chat.completions.create(
            model=oa.get("model", "gpt-4o"),
            max_tokens=oa.get("max_tokens", 2048),
            temperature=oa.get("temperature", 0.7),
            messages=messages,
            stream=True,
        )

        chunks = []
        for chunk in response:
            if not chunk.choices:
                break
            delta = chunk.choices[0].delta.content
            if delta:
                print(delta, end="", flush=True)
                chunks.append(delta)

        print("\n" + "=" * 50 + "\n")
        story_text = "".join(chunks)

        title = extract_title(story_text)
        save_text(story_text, self.out_dir, title)
        return story_text

    def run_interactive(self):
        print("=" * 50)
        print("  故事创作 Agent")
        print("  输入故事素材，AI 帮你扩展成完整故事")
        print("  输入 'quit' 或 'exit' 退出")
        print("=" * 50)

        while True:
            print()
            brief = input("请输入故事素材（人物、情节或关键词）：").strip()
            if not brief:
                continue
            if brief.lower() in ("quit", "exit"):
                print("再见！")
                break
            self.expand_story(brief)


# ── 配音 Agent ─────────────────────────────────────────────────────────────────

class NarrationAgent:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.client = build_client(self.cfg)
        self.out_dir = ensure_output_dir(self.cfg)

    def _tts_params(self) -> dict:
        t = self.cfg.get("tts", {})
        return {
            "model": t.get("model", "tts-1"),
            "voice": t.get("voice", "nova"),
            "speed": t.get("speed", 1.0),
            "response_format": t.get("output_format", "mp3"),
        }

    def _clean_for_speech(self, text: str) -> str:
        """去掉格式标记，保留适合朗读的纯文本。"""
        text = re.sub(r"【.+?】", "", text)   # 去除【标题】【正文】等标记
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def narrate_text(self, text: str, stem: str = "") -> Path:
        """对任意文本生成配音，返回音频文件路径。"""
        params = self._tts_params()
        speech_text = self._clean_for_speech(text)
        fmt = params["response_format"]

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{ts}_{slugify(stem) if stem else 'narration'}.{fmt}"
        audio_path = self.out_dir / filename

        print(f"\n正在生成配音（voice={params['voice']}，model={params['model']}）...")

        with self.client.audio.speech.with_streaming_response.create(
            input=speech_text,
            model=params["model"],
            voice=params["voice"],
            speed=params["speed"],
            response_format=params["response_format"],
        ) as resp:
            resp.stream_to_file(audio_path)

        print(f"[配音已保存] {audio_path}")
        return audio_path

    def narrate_file(self, txt_path: str) -> Path:
        """读取已保存的故事文本文件并配音。"""
        path = Path(txt_path)
        text = path.read_text(encoding="utf-8")
        return self.narrate_text(text, stem=path.stem)

    def run_interactive(self):
        print("=" * 50)
        print("  配音 Agent")
        print("  输入故事文本文件路径，或直接粘贴故事内容")
        print("  输入 'quit' 或 'exit' 退出")
        print("=" * 50)

        while True:
            print()
            source = input("请输入文本文件路径（或直接粘贴故事内容，空行结束）：").strip()
            if not source:
                continue
            if source.lower() in ("quit", "exit"):
                print("再见！")
                break

            if Path(source).is_file():
                self.narrate_file(source)
            else:
                # 多行粘贴模式
                lines = [source]
                print("（继续粘贴，输入空行结束）")
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
                self.narrate_text("\n".join(lines))


# ── 入口 ──────────────────────────────────────────────────────────────────────

USAGE = """
用法:
  python main.py story  [素材]     生成并保存故事
  python main.py tts    [文件路径]  对已保存文本整体配音
  python main.py pic    [文件路径]  对已保存文本生成配图
  python main.py video  [stem]     根据配图场景生成对齐视频
  python main.py all    [素材]     全流程：故事 + 配图 + 逐场景配音 + 视频
  python main.py                   交互菜单
"""


def main():
    args = sys.argv[1:]

    if not args:
        print(USAGE)
        mode = input("请选择模式（story / tts / pic / video / all）：").strip().lower()
        args = [mode]

    mode = args[0].lower()

    if mode == "story":
        agent = StoryAgent()
        brief = " ".join(args[1:]) or input("请输入故事素材：").strip()
        agent.expand_story(brief)

    elif mode == "tts":
        agent = NarrationAgent()
        if len(args) > 1:
            agent.narrate_file(args[1])
        else:
            agent.run_interactive()

    elif mode == "pic":
        agent = PictureAgent()
        if len(args) > 1:
            agent.generate_from_file(args[1])
        else:
            txt = input("请输入故事文本文件路径：").strip()
            agent.generate_from_file(txt)

    elif mode == "video":
        agent = VideoAgent()
        stem = " ".join(args[1:]) or input("请输入故事 stem（配图目录名）：").strip()
        agent.assemble_from_stem(stem)

    elif mode == "all":
        brief = " ".join(args[1:]) or input("请输入故事素材：").strip()
        story_agent = StoryAgent()
        picture_agent = PictureAgent()
        video_agent = VideoAgent()

        story_text = story_agent.expand_story(brief)
        title = extract_title(story_text)
        picture_agent.generate_for_story(story_text, stem=title)  # 生成配图+scenes.json
        video_agent.assemble_from_stem(title)                      # 逐场景配音+合成视频

    else:
        print(USAGE)


if __name__ == "__main__":
    main()
