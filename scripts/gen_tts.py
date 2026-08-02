"""gen_tts.py — 旁白配音（三级兜底：apiz speak → minimaxi 直连 → edge-tts）

纸片风第 8 步：按场景生成旁白 mp3 + timeline.json（含每段时长，供回写 Root.tsx frames）。

三级兜底设计（按优先级）：
  1. apiz speak（统一鉴权，内置下载，model=speech-2.8-hd）
  2. apiz 失败 → 直连 api.minimaxi.com/v1/t2a_v2
     （从 .env 读 minimaxi=KEY，model=speech-02-hd）
  3. minimaxi 不可用（无 KEY 或 API 失败）→ edge-tts 兜底
     （微软免费 TTS，无需 key，需 `pip install edge-tts`）

voice 名兼容：narration.yaml 用 MiniMax 风格的 voice（如 female-shaonv），
edge-tts 兜底时通过 MINIMAX_TO_EDGE_VOICE 映射到对应中文 neural voice。

输入 narration.yaml：
  voice: female-shaonv
  speed: 1.0
  scenes:
    - id: s01
      text: "盛唐长安，万邦来朝……"
    - id: s02
      text: "..."

输出：
  public/audio/narration/s01.mp3 s02.mp3 ...
  public/audio/narration/timeline.json  # [{id, file, seconds, frames_source, frames_playback}]

frames 计算（对齐 SKILL.md 的回写公式）：
  sourceFrames = ceil(时长秒 × 30) + 15
  playbackFrames = ceil(sourceFrames / 1.2)   # 1.2x 交付节奏
"""
from __future__ import annotations
import argparse
import json
import math
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lib_apiz import speak as apiz_speak  # noqa: E402

FPS = 30
PLAYBACK_RATE = 1.2  # 交付节奏（对齐 sketch-story 系列默认）


# ============================================================================
# 路径 2：直连 MiniMax API（fallback）
# ============================================================================

def find_minimax_key() -> str | None:
    """从 .env 读 minimaxi=KEY（和 poem-video-template/gen_tts.py 一致）。

    找不到时返回 None（不再抛异常），让上层决定是否继续 fallback 到 edge-tts。
    """
    candidates = [
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
        Path.cwd().parent.parent / ".env",  # video-spec-builder-main/.env
    ]
    for p in candidates:
        if p.exists():
            text = p.read_text(encoding="utf-8")
            m = re.search(r"minimaxi\s*=\s*(\S+)", text)
            if m:
                return m.group(1)
    return None


def call_tts_direct(
    text: str, out_path: Path, voice: str, speed: float,
    model: str = "speech-02-hd",
) -> Path:
    """直连 api.minimaxi.com/v1/t2a_v2（apiz 不可用时的 fallback）。

    注意：调用方应先 try find_minimax_key() 判断是否有 KEY，
    没有时直接跳过本函数、走 edge-tts 兜底。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    api_key = find_minimax_key()
    if not api_key:
        raise RuntimeError("minimaxi=KEY 未配置（.env 缺失或未含 minimaxi=...）")
    payload = json.dumps({
        "model": model,
        "text": text,
        "stream": False,
        "voice_setting": {"voice_id": voice, "speed": speed, "vol": 1.0, "pitch": 0},
        "audio_setting": {"sample_rate": 32000, "bitrate": 128000, "format": "mp3", "channel": 1},
        "output_format": "url",
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.minimaxi.com/v1/t2a_v2",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("base_resp", {}).get("status_code") != 0:
        raise RuntimeError(f"MiniMax 错误: {data.get('base_resp')}")
    audio = data["data"]["audio"]
    if audio.startswith("http"):
        with urllib.request.urlopen(audio, timeout=60) as r:
            out_path.write_bytes(r.read())
    else:
        out_path.write_bytes(bytes.fromhex(audio))
    return out_path


# ============================================================================
# 路径 3：edge-tts 兜底（微软免费 TTS，无需 key、无需余额）
# ============================================================================

# MiniMax voice → edge-tts voice 映射（常用 5 个）
# narration.yaml 用 MiniMax 风格的 voice，edge-tts 兜底时按此表映射。
# 找不到映射时回退到 zh-CN-XiaoxiaoNeural（最通用的中文女声）。
MINIMAX_TO_EDGE_VOICE = {
    "female-shaonv": "zh-CN-XiaoxiaoNeural",   # 少女（最常用）
    "female-yujie": "zh-CN-XiaoyiNeural",       # 温柔女
    "female-chengshu": "zh-CN-XiaomengNeural",  # 成熟女
    "male-qn-jingying": "zh-CN-YunxiNeural",    # 男青年
    "male-qn-qingse": "zh-CN-YunyangNeural",    # 男青年（沉稳）
    "presenter_male": "zh-CN-YunxiNeural",
    "presenter_female": "zh-CN-XiaoxiaoNeural",
}


def call_tts_edge(
    text: str, out_path: Path, voice: str = "zh-CN-XiaoxiaoNeural", speed: float = 1.0,
) -> Path:
    """调 edge-tts（微软免费 TTS）兜底生成 mp3。

    依赖：`pip install edge-tts`
    优点：免费、无需 key、无需余额、网络通即可。
    缺点：edge-tts voice 名是 neural 格式（如 zh-CN-XiaoxiaoNeural），
         和 MiniMax 的 voice 名（female-shaonv）不同，调用方负责映射。
    """
    try:
        import edge_tts  # type: ignore
    except ImportError:
        raise RuntimeError(
            "edge-tts 未安装，请运行 `pip install edge-tts` 后重试。"
            "edge-tts 是微软免费 TTS 兜底，无 KEY 时的最后一级 fallback。"
        )
    import asyncio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # speed 0.5~2.0 → edge-tts rate 百分比（"+0%" 为原速）
    rate_pct = round((speed - 1.0) * 100)
    rate_str = f"{rate_pct:+d}%"

    async def _gen() -> None:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
        await comm.save(str(out_path))

    asyncio.run(_gen())
    if not out_path.exists() or out_path.stat().st_size < 100:
        raise RuntimeError(f"edge-tts 失败：{out_path} 未生成或为空")
    return out_path


# ============================================================================
# 公共：时长测量 + timeline
# ============================================================================

def ffprobe_duration(path: Path) -> float:
    """用 ffprobe 量音频时长（秒）。"""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 失败: {proc.stderr}")
    return float(proc.stdout.strip())


def gen_tts_with_fallback(
    text: str, out_path: Path, voice: str, speed: float,
) -> str:
    """三级兜底：apiz speak → minimaxi 直连 → edge-tts。返回用了哪条路径。

    路径优先级：
      1. apiz speak（统一鉴权，需 apiz 余额）
      2. minimaxi 直连（需 .env 配 minimaxi=KEY，余额消耗 MiniMax 账号）
      3. edge-tts（微软免费 TTS，无需 key/余额，需 pip install edge-tts）

    即便 .env 没有 minimaxi=KEY 也会自动 fallback 到 edge-tts，不会硬失败。
    """
    # —— 路径 1：apiz speak ——
    try:
        apiz_speak(text, out_path, voice=voice, speed=speed)
        return "apiz"
    except RuntimeError as e:
        print(f"  apiz speak 失败 ({e})", file=sys.stderr)

    # —— 路径 2：直连 minimaxi（仅在 .env 有 KEY 时尝试）——
    api_key = find_minimax_key()
    if api_key:
        try:
            call_tts_direct(text, out_path, voice, speed)
            return "minimaxi"
        except Exception as e:
            print(f"  minimaxi 直连失败 ({e})", file=sys.stderr)
    else:
        print(
            "  未配置 minimaxi=KEY（.env 缺失或不含 minimaxi=...），跳过 minimaxi 直连",
            file=sys.stderr,
        )

    # —— 路径 3：edge-tts 兜底（免费、无需 key）——
    edge_voice = MINIMAX_TO_EDGE_VOICE.get(voice, "zh-CN-XiaoxiaoNeural")
    if voice not in MINIMAX_TO_EDGE_VOICE:
        print(
            f"  voice '{voice}' 未在 MiniMax→edge 映射表里，"
            f"edge-tts 兜底用默认 zh-CN-XiaoxiaoNeural",
            file=sys.stderr,
        )
    print(
        f"  fallback 到 edge-tts (voice={edge_voice}, rate={(speed-1)*100:+.0f}%) ...",
        file=sys.stderr,
    )
    call_tts_edge(text, out_path, edge_voice, speed)
    return "edge"


# ============================================================================
# 主流程
# ============================================================================

def load_narration(path: Path) -> dict:
    import yaml  # type: ignore
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(
        description="旁白配音（三级兜底：apiz speak → minimaxi 直连 → edge-tts）+ 生成 timeline.json",
    )
    parser.add_argument("narration_yaml", help="narration.yaml 路径")
    parser.add_argument(
        "--out-dir", default="public/audio/narration",
        help="输出目录（默认 public/audio/narration/）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印不生成")
    args = parser.parse_args()

    spec = load_narration(Path(args.narration_yaml))
    voice = spec.get("voice", "female-shaonv")
    speed = float(spec.get("speed", 1.0))
    scenes = spec["scenes"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timeline = []
    for sc in scenes:
        sid = sc["id"]
        text = sc["text"].strip()
        out_path = out_dir / f"{sid}.mp3"
        print(f"[{sid}] {text[:30]}...")

        if args.dry_run:
            print(f"  (dry-run) voice={voice} speed={speed}")
            continue

        if out_path.exists():
            print(f"  已存在，跳过（删掉可重新生成）")
        else:
            path_used = gen_tts_with_fallback(text, out_path, voice, speed)
            print(f"  生成完成 ({path_used})")

        seconds = ffprobe_duration(out_path)
        # 帧数计算（对齐 SKILL.md 公式）
        source_frames = math.ceil(seconds * FPS) + 15
        playback_frames = math.ceil(source_frames / PLAYBACK_RATE)
        timeline.append({
            "id": sid,
            "file": str(out_path.relative_to(out_dir.parent.parent.parent)) if out_path.parent.parent.parent in out_path.parents else str(out_path),
            "text": text,
            "seconds": round(seconds, 2),
            "frames_source": source_frames,
            "frames_playback": playback_frames,
        })
        print(f"  时长 {seconds:.2f}s → source {source_frames}帧 / playback {playback_frames}帧")

    timeline_path = out_dir / "timeline.json"
    timeline_path.write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\ntimeline 写入 {timeline_path}")
    print("下一步：用 frames_playback 回写 Root.tsx 的 SCENES 表 frames 字段")


if __name__ == "__main__":
    main()
