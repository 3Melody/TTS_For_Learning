import os

# Check if CUDA (GPU) is available, otherwise warn user
import torch
if not torch.cuda.is_available():
    print("WARNING: CUDA is not available. Training on CPU will be extremely slow!")

from trainer import Trainer, TrainerArgs

from TTS.tts.configs.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits, VitsArgs, VitsAudioConfig
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

# 1. Define Dataset Configuration
# สมมติว่าไฟล์ dataset อยู่ที่ folder "dataset" และมี metadata.csv
# Format metadata.csv should be: audio_file_name.wav|Transcription text
dataset_config = BaseDatasetConfig(
    formatter="ljspeech", 
    meta_file_train="metadata.csv", 
    path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
)

# 2. Define Model Configuration (VITS)
config = VitsConfig(
    audio=VitsAudioConfig(
        sample_rate=22050,
        win_length=1024,
        hop_length=256,
        num_mels=80,
        mel_fmin=0,
        mel_fmax=None,
    ),
    run_name="vits_thai_test",
    batch_size=16, # ลดลงถ้า GPU memory ไม่พอ (e.g., 8 or 4)
    eval_batch_size=4,
    batch_group_size=5,
    num_loader_workers=4,
    num_eval_loader_workers=4,
    run_eval=True,
    test_delay_epochs=-1,
    epochs=1000, # จำนวนรอบ train
    text_cleaner="basic_cleaners", # สำหรับภาษาไทยอาจจะต้อง custom cleaner หรือใช้ phonemes
    use_phonemes=False, # เริ่มต้น simple ก่อน
    phoneme_language="th",
    phoneme_cache_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "phoneme_cache"),
    compute_input_seq_cache=True,
    print_step=25,
    print_eval=False,
    mixed_precision=True,
    output_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_output"),
    datasets=[dataset_config],
)

# 3. Initialize Audio Processor
ap = AudioProcessor.init_from_config(config)

# 4. Initialize Tokenizer (Important for text processing)
tokenizer, config = TTSTokenizer.init_from_config(config)

# 5. Load data samples
train_samples, eval_samples = load_tts_samples(
    dataset_config,
    eval_split=True,
    eval_split_max_size=config.eval_split_max_size,
    eval_split_size=config.eval_split_size,
)

# 6. Initialize Model
model = Vits(config, ap, tokenizer, speaker_manager=None)

# 7. Initialize Trainer
trainer = Trainer(
    TrainerArgs(),
    config,
    output_path=config.output_path,
    model=model,
    train_samples=train_samples,
    eval_samples=eval_samples,
)

# 8. Start Training
if __name__ == "__main__":
    print("Starting training...")
    trainer.fit()
