# DCNv2 (PyTorch 2.x & CUDA 12+ Support)

This is a maintained fork of [DCNv2](https://github.com/lucasjinreal/DCNv2_latest). It has been updated to fix compilation errors on modern PyTorch and CUDA environments.

**Key Updates in this Fork:**
- ✅ **Fixed:** Replaced deprecated `at::Tensor::data<T>()` with `data_ptr<T>()` to support PyTorch 2.x.
- ✅ **Fixed:** Resolved `nvcc fatal: Unsupported gpu architecture 'compute_100'` errors by guiding proper CUDA architecture selection.

## 🛠 Prerequisites

- **Python**: 3.8+
- **PyTorch**: 2.0+ (Tested on 2.7)
- **CUDA**: 12.x (Tested on 12.1)

## 🚀 Installation

### Option 1: Install directly via pip (Easiest)
You can install this fork directly without cloning the repo. **Note:** You must use `--no-build-isolation` to use your current environment's PyTorch.

```bash
pip install --no-build-isolation git+https://github.com/7ZhangZY/DCNv2.git

```

### Option 2: Build from Source

If you need to modify the code:

1. **Clone the repository:**
```bash
git clone https://github.com/7ZhangZY/DCNv2.git
cd DCNv2

```


2. **(Important) Set CUDA Architectures:**
If you are using a newer GPU (RTX 30xx/40xx/A100/H100) and CUDA 12.x, you might encounter `Unsupported gpu architecture 'compute_100'`. Set this environment variable before installing to match your GPU support (example below covers most modern GPUs):
```bash
export TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0"

```


3. **Install:**
```bash
pip install --no-build-isolation -e .

```



---

## ⚠️ Troubleshooting Common Errors

**1. `nvcc fatal : Unsupported gpu architecture 'compute_100'**`

* **Reason:** Your PyTorch version tries to build for next-gen GPUs not supported by your local CUDA compiler.
* **Fix:** Set `export TORCH_CUDA_ARCH_LIST="8.0;8.6;..."` (see above) before running pip.

**2. `ModuleNotFoundError: No module named 'torch'**`

* **Reason:** `pip`'s build isolation creates a clean environment without PyTorch installed.
* **Fix:** Add the flag `--no-build-isolation` to your install command.
