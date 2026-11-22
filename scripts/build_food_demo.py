"""Encode recorded real browser frames with English captions; no model images generated."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default="runs/delivery_demo_v1/recording.json")
    args = parser.parse_args()
    path = Path(args.recording)
    data = json.loads(path.read_text())
    if not data.get("completed") or not 120 <= data["duration_seconds"] <= 300:
        raise ValueError("Use a completed 2-5 minute browser recording")
    output = path.parent / "foodcal_demo.mp4"
    if output.exists():
        raise ValueError("Video exists; choose a new recording directory to preserve evidence")
    frames, seconds = data["frames"], data["duration_seconds"]
    first = Image.open(path.parent / frames[0]["filename"])
    width, height = first.size
    fps, caption_height = 2, 110
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height + caption_height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV MP4 encoder is unavailable")
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 23)
    times, chapters = [frame["seconds"] for frame in frames], data["chapters"]
    chapter_times = [chapter["seconds"] for chapter in chapters]
    count, previous, canvas = round(seconds * fps), None, None
    try:
        for tick in range(count):
            moment = tick / fps
            index = max(0, bisect_right(times, moment) - 1)
            chapter = max(0, bisect_right(chapter_times, moment) - 1)
            if previous != (index, chapter):
                image = Image.open(path.parent / frames[index]["filename"]).convert("RGB")
                canvas = Image.new("RGB", (width, height + caption_height), "#20352a")
                canvas.paste(image, (0, 0))
                draw = ImageDraw.Draw(canvas)
                for line, text in enumerate(textwrap.wrap(chapters[chapter]["caption"], width=95)):
                    draw.text((22, height + 12 + line * 28), text, fill="white", font=font)
                previous = (index, chapter)
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    video = cv2.VideoCapture(str(output))
    actual_frames, actual_fps = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
    video.release()
    if actual_frames != count or actual_fps != fps:
        raise RuntimeError("Encoded video verification failed")
    result = {"video": str(output), "duration_seconds": count / fps, "fps": fps,
              "frame_count": count, "size": [width, height + caption_height],
              "scope": "Real Chrome screen capture with explanatory captions, no audio; not a measured detection benchmark", "verified": True}
    (path.parent / "video_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
