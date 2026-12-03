
import argparse
import base64
from collections import deque
import json
import time
import uuid
from pathlib import Path
from datetime import datetime

import cv2
import requests


SYSTEM_PROMPT = """
You are a visual posture annotation assistant.

Analyze the sitting posture of a person captured
using a front-facing laptop webcam.

Classify four independent posture characteristics:

1. forward_head:
   Head displaced forward relative to shoulders.

2. forward_torso_lean:
   Torso inclined forward relative to pelvis.

3. lateral_lean:
   Torso inclined sideways.

4. shoulder_asymmetry:
   One shoulder noticeably higher than the other.

For each characteristic:
- 1 means clearly present.
- 0 means clearly absent.
- null means insufficient visual evidence.

Consider camera perspective, body rotation,
occlusion and camera tilt.

Do not confuse proximity to the camera with
forward head displacement.

Do not guess depth relationships from frontal images.
Unknown labels are preferable to incorrect labels.

Return only valid JSON in this format:

{
    "person_detected": true,
    "labels": {
        "forward_head": null,
        "forward_torso_lean": null,
        "lateral_lean": null,
        "shoulder_asymmetry": null
    },
    "evidence": {
        "forward_head": "",
        "forward_torso_lean": "",
        "lateral_lean": "",
        "shoulder_asymmetry": ""
    },
    "requires_human_review": true
}
"""


def encode_image(frame):
    success, buffer = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    if not success:
        raise RuntimeError("Image encoding failed")

    return base64.b64encode(buffer).decode("utf-8")


def build_user_content(
    current_image: str,
    frame_history: deque[str] | None = None,
    neutral_image: str | None = None,
) -> list[dict]:
    """Build multimodal user content with optional neutral baseline and temporal history."""
    content: list[dict] = []

    if neutral_image is not None:
        content.extend([
            {
                "type": "text",
                "text": "Neutral reference posture (personal baseline):"
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{neutral_image}"
                }
            }
        ])

    if frame_history:
        for i, previous_image in enumerate(frame_history):
            content.extend([
                {
                    "type": "text",
                    "text": f"Previous frame {i + 1}:"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{previous_image}"
                    }
                }
            ])

    content.extend([
        {
            "type": "text",
            "text": "Current frame:"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{current_image}"
            }
        },
        {
            "type": "text",
            "text": (
                "Use the neutral reference (if provided) and previous frames as context. "
                "Compare changes in head and torso position. "
                "Generate labels ONLY for the current frame."
            )
        }
    ])

    return content


def generate_label(
    frame,
    server_url,
    model_id,
    frame_history: deque[str] | None = None,
    neutral_image: str | None = None,
):
    current_image = encode_image(frame)
    content = build_user_content(
        current_image,
        frame_history=frame_history,
        neutral_image=neutral_image,
    )

    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": content
            }
        ],
        "temperature": 0.1,
        "max_tokens": 1024,
        "stream": False,
        "response_format": {
            "type": "json_object"
        },
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    start = time.perf_counter()

    response = requests.post(
        f"{server_url}/v1/chat/completions",
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    reply_content = result["choices"][0]["message"]["content"]

    annotation = json.loads(reply_content)

    elapsed = time.perf_counter() - start

    if frame_history is not None:
        frame_history.append(current_image)

    return annotation, elapsed


def save_sample(
    frame,
    annotation,
    output_dir,
    elapsed,
    context_frames_count: int = 0,
    has_neutral_reference: bool = False,
):
    sample_id = uuid.uuid4().hex[:12]

    image_path = output_dir / "images" / f"{sample_id}.jpg"
    label_path = output_dir / "labels" / f"{sample_id}.json"

    if not cv2.imwrite(str(image_path), frame):
        raise RuntimeError("Failed to save image")

    record = {
        "sample_id": sample_id,
        "image": str(image_path),
        "timestamp": datetime.now().isoformat(),
        "inference_time_sec": round(elapsed, 3),
        "context_frames_count": context_frames_count,
        "has_neutral_reference": has_neutral_reference,
        "annotation_source": "gemma",
        "human_verified": False,
        "annotation": annotation
    }

    label_path.write_text(
        json.dumps(record, indent=4),
        encoding="utf-8"
    )

    print(f"\nSaved: {sample_id}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--server", required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", default="dataset")
    parser.add_argument(
        "--neutral",
        type=str,
        default=None,
        help="Optional path to a neutral reference posture image."
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=3,
        help="Number of previous frames to include as temporal context (default: 3)."
    )

    args = parser.parse_args()

    server_url = args.server.rstrip("/")
    output_dir = Path(args.output)
    frame_history: deque[str] = deque(maxlen=max(0, args.history_len))
    neutral_image: str | None = None

    if args.neutral:
        neutral_frame = cv2.imread(args.neutral)
        if neutral_frame is None:
            raise FileNotFoundError(f"Could not load neutral image: {args.neutral}")
        neutral_image = encode_image(neutral_frame)
        print(f"Loaded neutral reference: {args.neutral}")

    (output_dir / "images").mkdir(
        parents=True, exist_ok=True
    )

    (output_dir / "labels").mkdir(
        parents=True, exist_ok=True
    )

    # Discover the model from llama-server
    response = requests.get(
        f"{server_url}/v1/models",
        timeout=10
    )

    response.raise_for_status()

    model_id = response.json()["data"][0]["id"]

    print(f"Connected to: {server_url}")
    print(f"Model: {model_id}")

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\nSPACE: Capture and annotate")
    print("N: Capture neutral reference posture")
    print("C: Clear temporal frame history")
    print("Q: Quit\n")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            preview = cv2.flip(frame, 1)

            status_text = (
                f"SPACE: Capture | N: Neutral ({'YES' if neutral_image else 'NO'}) | "
                f"C: Clear ({len(frame_history)}/{frame_history.maxlen or 0}) | Q: Quit"
            )
            cv2.putText(
                preview,
                status_text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.imshow("Posture Annotation", preview)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("n"):
                neutral_image = encode_image(frame)
                neutral_path = output_dir / "neutral_reference.jpg"
                cv2.imwrite(str(neutral_path), frame)
                print(f"\nNeutral reference captured: {neutral_path}")

            if key == ord("c"):
                frame_history.clear()
                print("\nTemporal frame history cleared.")

            if key == ord(" "):
                print("\nSending image to Gemma...")
                context_count = len(frame_history)

                try:
                    annotation, elapsed = generate_label(
                        frame,
                        server_url,
                        model_id,
                        frame_history=frame_history,
                        neutral_image=neutral_image,
                    )

                    print(json.dumps(annotation, indent=4))
                    print(f"\nInference: {elapsed:.2f}s")

                    save_sample(
                        frame,
                        annotation,
                        output_dir,
                        elapsed,
                        context_frames_count=context_count,
                        has_neutral_reference=neutral_image is not None,
                    )

                except (
                    requests.RequestException,
                    ValueError,
                    KeyError,
                    RuntimeError
                ) as error:
                    print(f"Annotation failed: {error}")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
