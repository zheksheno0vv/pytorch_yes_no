from fastapi import FastAPI, UploadFile, File, HTTPException
import torch
import torch.nn as nn
import torchaudio
import torch.nn.functional as F
import io
import uvicorn
import soundfile as sf
from numpy.conftest import dtype
from sympy.core.random import sample


class YESNOAudio(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8,8))
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 2)
    )
  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x

type_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# labels = torch.load('labels.pth')


model = YESNOAudio()
model.load_state_dict(torch.load('audio_yesno (1).pth', map_location=type_device))
model.to(type_device)
model.eval()


transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=8000,
    n_mels=64
)

max_len = 100


def preprocess_audio(waveform, sample_rate):
    if sample_rate != 8000:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=8000)
        waveform = resampler(torch.tensor(waveform))

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    if spec.shape[1] < max_len:
        pad_amount = max_len - spec.shape[1]
        spec = F.pad(spec, (0, pad_amount))

    return spec

label = ['YES', 'NO']

app = FastAPI()

@app.post('/predict/')
async def predict_audio(file: UploadFile = File(...,)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="файл пустой")
        waveform, sample_rate = sf.read(io.BytesIO(data), dtype='float32')
        waveform = torch.tensor(waveform).T

        spec = preprocess_audio(waveform, sample_rate).unsqueeze(0).to(type_device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_idx = torch.argmax(y_pred, dim=1).item()
            pred_label = label[pred_idx]


        return {"class_index": pred_idx, "class_label": pred_label}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__  == '__main__':
    uvicorn.run(app, host='127.0.0.1',  port=8000)