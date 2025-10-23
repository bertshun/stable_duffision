import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torchaudio

# デバイス設定: MPS
device = "mps" if torch.backends.mps.is_available() else "cpu"

# モデルとプロセッサをロード
model_name = "facebook/wav2vec2-base-960h"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)

# 音声ファイル読み込み
speech_array, sampling_rate = torchaudio.load("sample.wav")
if sampling_rate != 16000:
    resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
    speech_array = resampler(speech_array)

# 入力テンソル作成
input_values = processor(speech_array.squeeze().numpy(), return_tensors="pt", sampling_rate=16000).input_values.to(device)

# 推論
with torch.no_grad():
    logits = model(input_values).logits

# 文字列に変換
predicted_ids = torch.argmax(logits, dim=-1)
transcription = processor.batch_decode(predicted_ids)[0]

print("🎤 Transcription:", transcription)
