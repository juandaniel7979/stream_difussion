# check_raft_ckpt.py
import torch, sys
from types import SimpleNamespace
sys.path.append("./RAFT/core")   # ajusta si tu ruta es distinta
from raft import RAFT

CKPT = "models/raft-sintel.pth"   # ajusta al path de tu .pth

def load_ckpt(path):
    ck = torch.load(path, map_location="cpu")
    # unwrap common wrappers
    for key in ("state_dict", "model", "model_state_dict", "state"):
        if isinstance(ck, dict) and key in ck:
            ck = ck[key]
    # if DataParallel saved with "module."
    if isinstance(ck, dict):
        keys = list(ck.keys())
        if any(k.startswith("module.") for k in keys):
            ck = {k.replace("module.", ""): v for k, v in ck.items()}
    if not isinstance(ck, dict):
        raise RuntimeError("Checkpoint loaded but is not a dict of parameters.")
    return ck

ck = load_ckpt(CKPT)
ck_keys = set(ck.keys())
print(f"\nCheckpoint '{CKPT}' cargado. Total keys: {len(ck_keys)}")
print("Ejemplos (primeras 30) de keys del checkpoint:")
print(list(ck_keys)[:30])

# Compara con modelos small y full
for small in (True, False):
    args = SimpleNamespace(small=small, mixed_precision=False, alternate_corr=False)
    model = RAFT(args)
    model_keys = set(model.state_dict().keys())
    missing = model_keys - ck_keys
    extra   = ck_keys - model_keys
    print("\n============================")
    print(f"RAFT small={small}: modelo espera {len(model_keys)} keys")
    print(f" -> Missing keys (model ⧵ ckpt): {len(missing)}")
    print("    ejemplos:", list(missing)[:10])
    print(f" -> Extra keys (ckpt ⧵ model): {len(extra)}")
    print("    ejemplos:", list(extra)[:10])
    # sanity ratio
    matched = len(model_keys & ck_keys)
    print(f" -> Matched keys: {matched} (ratio {matched/len(model_keys):.2%})")

# si quieres intentar cargar relajado:
try:
    args = SimpleNamespace(small=False, mixed_precision=False, alternate_corr=False)
    m = RAFT(args)
    missing_info = m.load_state_dict(ck, strict=False)
    print("\nCarga con strict=False completada.")
    print("Missing keys (en modelo):", len(missing_info.missing_keys))
    print("Unexpected keys (en checkpoint):", len(missing_info.unexpected_keys))
except Exception as e:
    print("\nNo se pudo hacer load_state_dict(strict=False):", e)
