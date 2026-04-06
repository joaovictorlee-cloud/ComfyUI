#!/usr/bin/env python3
"""
Fluxo padrão ComfyUI: IPAdapter FaceID Portrait com múltiplas saídas.

Baseado no workflow da tela:
- 1 imagem de entrada (rosto)
- IPAdapter FaceID Portrait (style transfer) para preservar o rosto
- Múltiplos prompts geram múltiplas imagens de saída

Uso:
    python run_faceid_multi.py                          # usa marcinho3.png com prompts padrão
    python run_faceid_multi.py minha_foto.png            # usa outra imagem
    python run_faceid_multi.py minha_foto.png "astronaut in space" "oil painting"
"""

import json
import urllib.request
import time
import uuid
import sys
import random
import copy

SERVER = "127.0.0.1:8188"

# Prompts padrão - cada um gera uma saída diferente
DEFAULT_STYLES = [
    {
        "name": "dog",
        "positive": "image of this man but he is a dog, furry, cute dog face, photorealistic, high quality",
        "negative": "photo, blurry, noisy, messy, lowres, jpeg, artifacts, ill, distorted, malformed, naked",
    },
    {
        "name": "astronaut",
        "positive": "this person as an astronaut in space, NASA suit, earth in background, cinematic lighting, high quality, 8k",
        "negative": "blurry, noisy, messy, lowres, jpeg, artifacts, distorted, malformed, bad anatomy",
    },
    {
        "name": "medieval",
        "positive": "this person as a medieval knight, armor, castle background, dramatic lighting, oil painting style, masterpiece",
        "negative": "blurry, noisy, messy, lowres, jpeg, artifacts, distorted, malformed, modern objects",
    },
    {
        "name": "anime",
        "positive": "this person in anime style, vibrant colors, detailed illustration, studio ghibli inspired, beautiful",
        "negative": "blurry, noisy, lowres, bad anatomy, bad hands, text, watermark, signature",
    },
    {
        "name": "cyberpunk",
        "positive": "this person in cyberpunk city, neon lights, futuristic, blade runner style, rain, cinematic, high quality",
        "negative": "blurry, noisy, messy, lowres, jpeg, artifacts, distorted, malformed, bad anatomy",
    },
]

NEGATIVE_DEFAULT = "photo, blurry, noisy, messy, lowres, jpeg, artifacts, ill, distorted, malformed, naked"


def build_workflow(input_image, positive_prompt, negative_prompt, filename_prefix, seed):
    """
    Monta o workflow ComfyUI no formato API.

    Fluxo:
      LoadImage → IPAdapter FaceID Portrait → KSampler → VAEDecode → SaveImage
      CheckpointLoader → model, clip, vae
      CLIPTextEncode (positive/negative)
    """
    return {
        # Checkpoint
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": "DreamShaper_8_pruned.safetensors"
            }
        },
        # Load input image (face reference)
        "2": {
            "class_type": "LoadImage",
            "inputs": {
                "image": input_image
            }
        },
        # IPAdapter Unified Loader FaceID
        "3": {
            "class_type": "IPAdapterUnifiedLoaderFaceID",
            "inputs": {
                "model": ["1", 0],
                "preset": "FACEID PORTRAIT (style transfer)",
                "lora_strength": 0.6,
                "provider": "CoreML"
            }
        },
        # Positive prompt
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": positive_prompt,
                "clip": ["1", 1]
            }
        },
        # Negative prompt
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt,
                "clip": ["1", 1]
            }
        },
        # IPAdapter FaceID apply
        "6": {
            "class_type": "IPAdapterFaceID",
            "inputs": {
                "model": ["3", 0],
                "ipadapter": ["3", 1],
                "image": ["2", 0],
                "weight": 0.85,
                "weight_faceidv2": 1.0,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 1.0,
                "embeds_scaling": "V only"
            }
        },
        # Empty latent (512x512 for SD1.5)
        "7": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": 512,
                "height": 512,
                "batch_size": 1
            }
        },
        # KSampler
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["6", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["7", 0],
                "seed": seed,
                "steps": 20,
                "cfg": 7.0,
                "sampler_name": "euler_ancestral",
                "scheduler": "normal",
                "denoise": 1.0
            }
        },
        # VAE Decode
        "9": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["8", 0],
                "vae": ["1", 2]
            }
        },
        # Save Image
        "10": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["9", 0],
                "filename_prefix": filename_prefix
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


def wait_for_completion(prompt_id, timeout=300):
    """Espera o prompt completar, retorna lista de imagens geradas."""
    for i in range(timeout):
        time.sleep(1)
        history = get_history(prompt_id)
        if prompt_id in history:
            outputs = history[prompt_id].get("outputs", {})
            status = history[prompt_id].get("status", {})
            if status.get("completed", False) or outputs:
                images = []
                for node_id, output in outputs.items():
                    if "images" in output:
                        for img in output["images"]:
                            images.append(img["filename"])
                return images
            if status.get("status_str") == "error":
                msgs = status.get("messages", [])
                raise Exception(f"Erro na geração: {json.dumps(msgs, indent=2)}")
        if i % 15 == 0 and i > 0:
            print(f"  Aguardando... ({i}s)")
    raise Exception(f"Timeout após {timeout}s")


def main():
    # Parse argumentos
    input_image = sys.argv[1] if len(sys.argv) > 1 else "marcinho3.png"

    # Se passou prompts customizados na linha de comando
    if len(sys.argv) > 2:
        styles = []
        for i, prompt in enumerate(sys.argv[2:]):
            name = prompt[:20].replace(" ", "_").lower()
            styles.append({
                "name": name,
                "positive": prompt + ", high quality, detailed",
                "negative": NEGATIVE_DEFAULT,
            })
    else:
        styles = DEFAULT_STYLES

    print(f"========================================")
    print(f"  ComfyUI FaceID Portrait - Multi Output")
    print(f"========================================")
    print(f"  Imagem de entrada: {input_image}")
    print(f"  Estilos: {len(styles)}")
    for s in styles:
        print(f"    - {s['name']}")
    print(f"========================================\n")

    all_outputs = []

    for idx, style in enumerate(styles):
        seed = random.randint(1, 2**32)
        prefix = f"faceid_{style['name']}"

        print(f"[{idx+1}/{len(styles)}] Gerando: {style['name']}...")
        workflow = build_workflow(
            input_image=input_image,
            positive_prompt=style["positive"],
            negative_prompt=style["negative"],
            filename_prefix=prefix,
            seed=seed,
        )

        result = queue_prompt(workflow)
        prompt_id = result["prompt_id"]

        if result.get("node_errors"):
            print(f"  ERRO nos nodes: {json.dumps(result['node_errors'], indent=2)}")
            continue

        try:
            images = wait_for_completion(prompt_id)
            for img in images:
                print(f"  Salvo: output/{img}")
                all_outputs.append(img)
        except Exception as e:
            print(f"  ERRO: {e}")
            continue

        print()

    print(f"========================================")
    print(f"  Concluído! {len(all_outputs)} imagens geradas:")
    for img in all_outputs:
        print(f"    output/{img}")
    print(f"========================================")


if __name__ == "__main__":
    main()
