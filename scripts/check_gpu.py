"""Run with the intended training Python: check CUDA convolution and backward."""
import json
import platform
import sys


def main():
    result = {"python": platform.python_version(), "python_executable": sys.executable,
              "python_3_11_or_newer": sys.version_info >= (3, 11), "gpu_check_passed": False}
    try:
        import torch

        result.update(pytorch=torch.__version__, cuda_build=torch.version.cuda,
                      cuda_available=torch.cuda.is_available(), gpu_count=torch.cuda.device_count())
        if result["cuda_available"]:
            result["gpus"] = [{"name": torch.cuda.get_device_name(i),
                "memory_gib": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2)}
                for i in range(result["gpu_count"])]
            torch.manual_seed(11)
            layer = torch.nn.Conv1d(5, 16, 3, padding=1).cuda()
            values = torch.ones((4, 5, 96), device="cuda")
            loss = layer(values).square().mean()
            loss.backward()
            torch.cuda.synchronize()
            result["gpu_check_passed"] = bool(torch.isfinite(loss).item() and
                torch.isfinite(layer.weight.grad).all().item() and layer.weight.grad.abs().sum().item() > 0)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["python_3_11_or_newer"] and result["gpu_check_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
