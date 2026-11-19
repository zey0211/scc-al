"""Gate C0 check: GPU works, enough disk, (optionally) W&B logging works.

Usage:
    python c0_check.py --data-dir /workspace/data            # GPU + disk
    python c0_check.py --data-dir /workspace/data --wandb    # + test W&B run

Exits with code 0 only if every check passes.
"""
import argparse
import shutil
import sys
import time

MIN_FREE_GB = 200


def check_gpu():
    import torch

    print(f"PyTorch {torch.__version__}")
    if not torch.cuda.is_available():
        print("FAIL  CUDA not available - no NVIDIA GPU visible to PyTorch")
        return False, {}
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    mem_gb = props.total_memory / 1e9
    print(f"GPU   {props.name}, {mem_gb:.1f} GB, CUDA {torch.version.cuda}")

    # 1) raw matmul throughput
    a = torch.randn(4096, 4096, device=dev)
    b = torch.randn(4096, 4096, device=dev)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    tflops = 20 * 2 * 4096**3 / (time.time() - t) / 1e12
    print(f"OK    matmul fp32 ~{tflops:.1f} TFLOPS")

    # 2) one training step of a small ViT-like Transformer on fake
    #    hyperspectral patches (batch 64, 202 bands -> 8x8 tokens)
    model = torch.nn.Sequential(
        torch.nn.Linear(202, 384),
        torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(384, 6, 1536, batch_first=True),
            num_layers=6,
        ),
    ).to(dev)
    head = torch.nn.Linear(384, 32).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()))
    x = torch.randn(64, 64, 202, device=dev)
    y = torch.randint(0, 32, (64,), device=dev)
    # V100/P100 (TRUBA akya-cuda/barbun-cuda) have no bfloat16 -> use float16
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=amp_dtype == torch.float16)
    print(f"      mixed precision: {amp_dtype}")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(10):
        with torch.autocast("cuda", dtype=amp_dtype):
            loss = torch.nn.functional.cross_entropy(head(model(x).mean(1)), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    step_ms = (time.time() - t) / 10 * 1000
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"OK    ViT train step {step_ms:.0f} ms, peak memory {peak_gb:.2f} GB")
    return True, {"gpu": props.name, "gpu_mem_gb": mem_gb, "tflops": tflops,
                  "vit_step_ms": step_ms, "vit_peak_gb": peak_gb}


def check_disk(path):
    free_gb = shutil.disk_usage(path).free / 1e9
    ok = free_gb >= MIN_FREE_GB
    print(f"{'OK  ' if ok else 'FAIL'}  {free_gb:.0f} GB free at {path} "
          f"(need >= {MIN_FREE_GB})")
    return ok, free_gb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=".", help="where the datasets will live")
    p.add_argument("--wandb", action="store_true", help="also log a test run")
    args = p.parse_args()

    gpu_ok, stats = check_gpu()
    disk_ok, free_gb = check_disk(args.data_dir)
    wandb_ok = True
    if args.wandb:
        try:
            import wandb
            run = wandb.init(project="scc-al", name="c0-check", job_type="setup")
            run.log({**stats, "disk_free_gb": free_gb})
            run.finish()
            print("OK    W&B test run logged (project 'scc-al')")
        except Exception as e:  # noqa: BLE001
            wandb_ok = False
            print(f"FAIL  W&B: {e}")

    passed = gpu_ok and disk_ok and wandb_ok
    print("\nGATE C0:", "PASSED" if passed else "NOT PASSED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
