"""P15 spike: does an AudioSeal watermark survive MP3 and a platform-style re-encode? Throwaway.
Usage: venv/bin/python -I p15_audioseal.py <episode.mp3> <out_dir>
"""
import os, subprocess, sys, time
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f  # torch 2.16 dropped it; spike-only shim
import numpy as np, soundfile as sf
from audioseal import AudioSeal

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
SR = 16000

def ff(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)

def load16(path):
    wav = os.path.join(out, "tmp16.wav"); ff("-i", path, "-ac", "1", "-ar", str(SR), wav)
    x, _ = sf.read(wav, dtype="float32"); return torch.from_numpy(x)[None, None, :]

t0 = time.time()
gen = AudioSeal.load_generator("audioseal_wm_16bits")
det = AudioSeal.load_detector("audioseal_detector_16bits")
T0=time.time()
print(f"models loaded {time.time()-t0:.1f}s")
x = load16(src)
msg = torch.randint(0, 2, (1, 16))
t0 = time.time()
CH = SR * 10
parts = []
with torch.no_grad():
    for i in range(0, x.shape[-1], CH):
        parts.append(gen.get_watermark(x[..., i:i + CH], SR, message=msg))
wm = torch.cat(parts, dim=-1)
y = x + wm
print(f"embedded {x.shape[-1]/SR:.0f}s of audio in {time.time()-t0:.1f}s")
snr = 10 * torch.log10(x.pow(2).mean() / wm.pow(2).mean())
print(f"watermark SNR {snr.item():.1f} dB")
sf.write(os.path.join(out, "wm16.wav"), y[0, 0].numpy(), SR)
sf.write(os.path.join(out, "clean16.wav"), x[0, 0].numpy(), SR)
ff("-i", os.path.join(out, "wm16.wav"), "-ar", "44100", "-b:a", "128k", os.path.join(out, "wm-128k.mp3"))
ff("-i", os.path.join(out, "wm-128k.mp3"), "-ac", "1", "-b:a", "64k", os.path.join(out, "wm-64k-mono.mp3"))
ff("-i", os.path.join(out, "wm-128k.mp3"), "-c:a", "aac", "-b:a", "96k", os.path.join(out, "wm-aac96.m4a"))
ff("-i", os.path.join(out, "wm-128k.mp3"), "-filter:a", "atempo=1.25", os.path.join(out, "wm-speed125.mp3"))
ff("-i", os.path.join(out, "clean16.wav"), "-ar", "44100", "-b:a", "128k", os.path.join(out, "clean-128k.mp3"))

def detect(path):
    z = load16(path)
    ps, bs = [], []
    with torch.no_grad():
        for i in range(0, z.shape[-1] - SR, SR * 10):
            p, m = det.detect_watermark(z[..., i:i + SR * 10], SR)
            ps.append(float(p)); bs.append((m.round().int() == msg).float().mean().item())
    return sum(ps) / len(ps), sum(bs) / len(bs)

t1 = time.time()
for name in ["wm-128k.mp3", "wm-64k-mono.mp3", "wm-aac96.m4a", "wm-speed125.mp3", "clean-128k.mp3"]:
    p, bits = detect(os.path.join(out, name))
    print(f"{name:18s} detection {p:.3f}  message bits right {bits:.2f}", flush=True)
print(f"detection of 5 files in {time.time()-t1:.1f}s", flush=True)
