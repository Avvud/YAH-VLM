import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info
import os

def test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing on {device}")

    print("Loading model...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")

    # Use the image that was last captured by the app
    img_path = "_tmp.jpg"
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found. Please run the app once to capture a frame.")
        return

    image = Image.open(img_path).convert("RGB")
    
    # Minimal message, no JSON constraint
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "What do you see in this image? Describe it in 2 sentences."}
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(device)

    print("Generating...")
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=100)

    generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print("\nMODEL RESPONSE:")
    print("-" * 30)
    print(response)
    print("-" * 30)

if __name__ == "__main__":
    test()
