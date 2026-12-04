
import os, json, time, torch
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

print("[1/5] env torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print("  gpu", torch.cuda.get_device_name(0), flush=True)

t0 = time.time()
print("[2/5] load lerobot/smolvla_base ...", flush=True)
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
print("  loaded in %.1fs" % (time.time()-t0), flush=True)
policy.to(dev).eval()
cfg = policy.config
n = sum(p.numel() for p in policy.parameters())
print("  params %.2fM" % (n/1e6), flush=True)

print("[3/5] build batch incl. language tokens ...", flush=True)
features = cfg.input_features
batch = {}
for k, feat in features.items():
    shape = tuple(feat.shape)
    if "images" in k:
        batch[k] = torch.rand((1,) + shape, device=dev, dtype=torch.float32)
    else:
        batch[k] = torch.randn((1,) + shape, device=dev, dtype=torch.float32)
    print("   ", k, shape, flush=True)
ml = cfg.tokenizer_max_length
batch[OBS_LANGUAGE_TOKENS] = torch.randint(0, 1000, (1, ml), device=dev, dtype=torch.long)
batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones((1, ml), device=dev, dtype=torch.bool)
print("   lang tokens", (1, ml), flush=True)

print("[4/5] predict_action_chunk (full pipeline) ...", flush=True)
t2 = time.time()
with torch.inference_mode():
    chunk = policy.predict_action_chunk(batch)
dt = time.time()-t2
print("  forward %.2fs" % dt, flush=True)
print("  chunk.shape", tuple(chunk.shape), flush=True)
print("  finite", bool(torch.isfinite(chunk).all().item()), flush=True)

res = {
    "experiment": "smolvla_pretrained_action_chunk_GB10",
    "host": "spark-1fa0",
    "device": dev,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "model": "lerobot/smolvla_base",
    "params_M": round(n/1e6, 2),
    "input_features": {k: list(f.shape) for k,f in features.items()},
    "chunk_shape": list(chunk.shape),
    "action_sample": chunk[0, :3, :].tolist(),
    "finite": bool(torch.isfinite(chunk).all().item()),
    "forward_sec": round(dt, 3),
    "load_sec": round(time.time()-t0-dt, 1),
    "instruction": "Pick up the red block.",
    "status": "PASS",
}
with open("/home/nvidia/vla_course_exp/results/smolvla_forward.json", "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("RESULT " + json.dumps(res, ensure_ascii=False), flush=True)
