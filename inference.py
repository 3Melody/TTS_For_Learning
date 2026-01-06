import os
import torch
from TTS.api import TTS

# Path to your best checkpoint (CHANGE THIS AFTER TRAINING)
# Example: "training_output/vits_thai_test-Date.../checkpoint_1000.pth"
MODEL_PATH = "path/to/best/checkpoint.pth" 
CONFIG_PATH = "path/to/config.json" # Usually in the same folder as checkpoint

# output file
OUTPUT_WAV = "output.wav"
TEXT = "สวัสดีครับ วันนี้อากาศดีมาก"

if not os.path.exists(MODEL_PATH) or MODEL_PATH == "path/to/best/checkpoint.pth":
    print(f"Please update MODEL_PATH in inference.py to point to your trained model.")
    print("Currently using default/pre-trained model just to test library installation...")
    
    # If no custom model, try load a default one (English usually) just to demo
    # Or just exit
    try:
        # List available models
        # TTS.list_models()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Running on {device}")
        
        # Load model definition
        # tts = TTS(model_path=MODEL_PATH, config_path=CONFIG_PATH, progress_bar=True, gpu=True if device=="cuda" else False)
        
        # For demo purposes, let's just use a pre-trained simple one if user hasn't trained yet
        # tts = TTS("tts_models/en/ljspeech/vits").to(device)
        # tts.tts_to_file(text="Hello world", file_path="output_en.wav")
        print("Please train your model first!")
    except Exception as e:
        print(e)
    
else:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading custom model from {MODEL_PATH} on {device}...")
    
    tts = TTS(model_path=MODEL_PATH, config_path=CONFIG_PATH, progress_bar=True, gpu=True if device=="cuda" else False)
    
    tts.tts_to_file(text=TEXT, file_path=OUTPUT_WAV)
    print(f"Generated audio saved to {OUTPUT_WAV}")
