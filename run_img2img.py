#!/usr/bin/env python3
"""Automate img2img generation via ComfyUI API."""

import json
import urllib.request
import urllib.parse
import time
import uuid
import sys

SERVER = "127.0.0.1:8188"

# img2img workflow using DreamShaper 8
WORKFLOW = {
    "1": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {
            "ckpt_name": "DreamShaper_8_pruned.safetensors"
        }
    },
    "2": {
        "class_type": "LoadImage",
        "inputs": {
            "image": "marcinho1.png"
        }
    },
    "3": {
        "class_type": "VAEEncode",
        "inputs": {
            "pixels": ["2", 0],
            "vae": ["1", 2]
        }
    },
    "4": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "text": "high quality, detailed, professional photography, sharp focus, 8k, masterpiece, best quality",
            "clip": ["1", 1]
        }
    },
    "5": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "text": "blurry, low quality, distorted, deformed, ugly, bad anatomy",
            "clip": ["1", 1]
        }
    },
    "6": {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["4", 0],
            "negative": ["5", 0],
            "latent_image": ["3", 0],
            "seed": 42,
            "steps": 20,
            "cfg": 7.0,
            "sampler_name": "euler_ancestral",
            "scheduler": "normal",
            "denoise": 0.45
        }
    },
    "7": {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["6", 0],
            "vae": ["1", 2]
        }
    },
    "8": {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["7", 0],
            "filename_prefix": "img2img_marcinho"
        }
    }
}


def queue_prompt(prompt):
    data = json.dumps({"prompt": prompt, "client_id": str(uuid.uuid4())}).encode("utf-8")
    req = urllib.request.Request(f"http://{SERVER}/prompt", data=data)
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read())


def get_history(prompt_id):
    resp = urllib.request.urlopen(f"http://{SERVER}/history/{prompt_id}")
    return json.loads(resp.read())


def main():
    print("Queueing img2img prompt...")
    result = queue_prompt(WORKFLOW)
    prompt_id = result["prompt_id"]
    print(f"Prompt ID: {prompt_id}")

    if result.get("node_errors"):
        print(f"Node errors: {json.dumps(result['node_errors'], indent=2)}")
        sys.exit(1)

    # Poll for completion
    print("Waiting for generation to complete...")
    for i in range(120):  # max ~2 min
        time.sleep(1)
        history = get_history(prompt_id)
        if prompt_id in history:
            outputs = history[prompt_id].get("outputs", {})
            status = history[prompt_id].get("status", {})
            if status.get("completed", False) or outputs:
                print("Generation complete!")
                # Find output images
                for node_id, output in outputs.items():
                    if "images" in output:
                        for img in output["images"]:
                            fname = img["filename"]
                            subfolder = img.get("subfolder", "")
                            print(f"Output image: output/{subfolder}/{fname}" if subfolder else f"Output image: output/{fname}")
                return
            if status.get("status_str") == "error":
                print(f"Error: {json.dumps(status, indent=2)}")
                sys.exit(1)
        if i % 10 == 0 and i > 0:
            print(f"  Still waiting... ({i}s)")

    print("Timed out waiting for generation.")
    sys.exit(1)


if __name__ == "__main__":
    main()
