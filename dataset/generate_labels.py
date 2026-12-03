
import argparse
import base64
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


def generate_label(frame, server_url, model_id):
    image = encode_image(frame)

    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:image/jpeg;base64,{image}"
                            )
                        }
                    },
                    {
                        "type": "text",
                        "text": "Annotate this sitting posture."
                    }
                ]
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

    content = result["choices"][0]["message"]["content"]

    annotation = json.loads(content)

    elapsed = time.perf_counter() - start

    return annotation, elapsed


def save_sample(frame, annotation, output_dir, elapsed):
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

    args = parser.parse_args()

    server_url = args.server.rstrip("/")
    output_dir = Path(args.output)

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
    print("Q: Quit\n")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            preview = cv2.flip(frame, 1)

            cv2.putText(
                preview,
                "SPACE: Capture | Q: Quit",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("Posture Annotation", preview)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" "):
                print("\nSending image to Gemma...")

                try:
                    annotation, elapsed = generate_label(
                        frame,
                        server_url,
                        model_id
                    )

                    print(json.dumps(annotation, indent=4))
                    print(f"\nInference: {elapsed:.2f}s")

                    save_sample(
                        frame,
                        annotation,
                        output_dir,
                        elapsed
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
