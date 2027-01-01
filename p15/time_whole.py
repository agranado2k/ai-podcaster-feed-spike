"""P15b spike: AudioSeal embed in one pass (no chunks), timed. Throwaway.
Usage: python -I time_whole.py <episode.mp3> <out_dir>"""
import os, subprocess, sys, time
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f
import soundfile as sf
from audioseal import AudioSeal
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); SR = 16000
wav = os.path.join(out, "in16.wav")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR), wav], check=True)
x = torch.from_numpy(sf.read(wav, dtype="float32")[0])[None, None, :]
gen = AudioSeal.load_generator("audioseal_wm_16bits")
t0 = time.time()
with torch.no_grad():
    wm = gen.get_watermark(x, SR, message=torch.randint(0, 2, (1, 16)))
print(f"whole-file embed of {x.shape[-1]/SR:.0f}s in {time.time()-t0:.1f}s, threads {torch.get_num_threads()}")
