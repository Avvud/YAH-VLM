"""
Blind Assistance - Obstacle Detector
Uses Qwen2-VL to detect obstacles and their direction (left / ahead / right)
"""

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info
import json, re, os


class ObstacleDetector:
    def __init__(self):
        print("[INIT] Loading Qwen2-VL...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INIT] Device: {self.device}")

        # Load model using the user's suggested pattern
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-2B-Instruct",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2-VL-2B-Instruct", 
            trust_remote_code=True
        )
        
        self.model.eval()
        print("[INIT] Ready!")

    def detect(self, image: Image.Image) -> dict:
        """
        Detects obstacles in the image and returns a JSON-friendly dict.
        """
        # Ensure image is in RGB
        image = image.convert("RGB")
        
        # Simpler prompt, asking the model to list everything first to "force" recognition
        prompt = (
            "List every object or person in this image and their direction (left, ahead, right) and near or far. "
            "Then, summarize this into a JSON object for navigation. "
            "JSON Format: {\"has_obstacle\": true, \"objects\": [{\"name\": \"...\", \"direction\": \"...\", \"distance\": \"...\"}]} "
            "If nothing is there: {\"has_obstacle\": false, \"objects\": []}"
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # Passing image directly as in working test_vlm.py
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Greedy search is often better for structured output
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False
            )
        
        generated_ids = [
            out[len(inp):] 
            for inp, out in zip(inputs.input_ids, output_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0].strip()
        
        print("\n" + "="*50)
        print("VLM RAW RESPONSE:")
        print(response)
        print("="*50 + "\n")
        
        return self._parse(response)

    def _parse(self, text: str) -> dict:
        # Remove potential markdown blocks
        text = re.sub(r"```(?:json)?\s*|```", "", text).strip()
        
        # Try to find the first '{' and last '}'
        start = text.find('{')
        end = text.rfind('}')
        
        if start != -1 and end != -1 and end > start:
            json_str = text[start:end+1]
            try:
                result = json.loads(json_str)
                if isinstance(result, dict) and "has_obstacle" in result:
                    result.setdefault("objects", [])
                    # Normalize direction names
                    for obj in result["objects"]:
                        if "direction" in obj:
                            d = obj["direction"].lower()
                            if "left" in d: obj["direction"] = "left"
                            elif "right" in d: obj["direction"] = "right"
                            else: obj["direction"] = "ahead"
                        
                        if "distance" in obj:
                            dist = obj["distance"].lower()
                            if "near" in dist: obj["distance"] = "near"
                            elif "far" in dist: obj["distance"] = "far"
                            else: obj["distance"] = "unknown"
                        else:
                            obj["distance"] = "unknown"
                    return result
            except Exception as e:
                print(f"[PARSE ERROR] Failed to parse JSON: {json_str}. Error: {e}")
        else:
            print(f"[PARSE ERROR] No JSON object found in response: {text}")
            
        return {"has_obstacle": False, "objects": []}

    def build_speech(self, result: dict) -> str:
        """Turn detection result into a short spoken sentence."""
        if not result.get("has_obstacle") or not result.get("objects"):
            return ""

        # Group by direction
        groups = {"left": [], "ahead": [], "right": []}
        for obj in result["objects"]:
            d = obj.get("direction", "ahead")
            if d in groups:
                groups[d].append(obj.get("name", "object"))

        parts = []
        for direction, items in groups.items():
            if items:
                names = ", ".join(dict.fromkeys(items))
                parts.append(f"{names} on your {direction}")

        return "Warning! " + ". ".join(parts) + "." if parts else ""