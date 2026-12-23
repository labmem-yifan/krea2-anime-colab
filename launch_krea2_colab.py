#!/usr/bin/env python3
"""Google Colab launcher for ComfyUI + Krea 2 (RAW / Turbo + Qwen3-VL-4B + Krea2Edit V2).

Features:
- Auto-detects GPU (L4 24GB -> fp8_scaled, A100 40GB/80GB -> bf16; overrideable with --precision).
- Clones/updates ComfyUI, ComfyUI-Manager, and lbouaraba/comfyui-krea2edit.
- Persists downloaded weights and generated outputs in Google Drive cache to skip redownloads.
- Optional --copy-to-local copies active precision models from Drive FUSE to local NVMe SSD for fast loading.
- Downloads official Comfy-Org Krea 2 templates and installs custom anime workflow JSONs if present.
- Exposes ComfyUI cleanly via Cloudflare Tunnel (trycloudflare.com) or localtunnel.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


OFFICIAL_WORKFLOW_TEMPLATES = {
    "official_image_krea2_turbo_t2i.json": (
        "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/"
        "templates/image_krea2_turbo_t2i.json"
    ),
    "official_image_krea2_turbo_int8_image_style_reference.json": (
        "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/"
        "templates/image_krea2_turbo_int8_image_style_reference.json"
    ),
}


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[CMD] {' '.join(str(x) for x in cmd)}" + (f"  (cwd={cwd})" if cwd else ""), flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def detect_gpu() -> Tuple[str, float]:
    """Return (gpu_name, vram_gb)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        name, mem_mb = [part.strip() for part in first_line.split(",", 1)]
        return name, float(mem_mb) / 1024.0
    except Exception:
        return "UNKNOWN", 0.0


def choose_precision(requested: str, gpu_name: str, vram_gb: float) -> str:
    if requested != "auto":
        return requested
    upper = gpu_name.upper()
    if "A100" in upper and vram_gb >= 38.0:
        return "bf16"
    if vram_gb >= 45.0:
        return "bf16"
    return "fp8_scaled"


def ensure_apt_tools() -> None:
    if shutil.which("aria2c") is None and shutil.which("apt-get") is not None:
        run_cmd(["apt-get", "update", "-qq"], check=False)
        run_cmd(["apt-get", "install", "-y", "-qq", "aria2"], check=False)


def ensure_python_packages() -> None:
    run_cmd(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_transfer", "pyyaml"],
        check=True,
    )


def clone_or_update(repo_url: str, dest: Path, branch: Optional[str] = None) -> None:
    if dest.exists() and (dest / ".git").exists():
        print(f"[GIT] Updating {dest.name} ...", flush=True)
        run_cmd(["git", "pull", "--ff-only"], cwd=dest, check=False)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["git", "clone", "--depth", "1"]
        if branch:
            cmd += ["-b", branch]
        cmd += [repo_url, str(dest)]
        run_cmd(cmd, check=True)


def install_comfyui(comfy_dir: Path, install_krea2edit: bool = True, install_white_chalk: bool = True) -> None:
    clone_or_update("https://github.com/Comfy-Org/ComfyUI.git", comfy_dir)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(comfy_dir / "requirements.txt")])

    custom_nodes = comfy_dir / "custom_nodes"
    manager_dir = custom_nodes / "ComfyUI-Manager"
    clone_or_update("https://github.com/Comfy-Org/ComfyUI-Manager.git", manager_dir)
    mgr_req = manager_dir / "requirements.txt"
    if mgr_req.exists():
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(mgr_req)], check=False)

    if install_krea2edit:
        edit_dir = custom_nodes / "comfyui-krea2edit"
        clone_or_update("https://github.com/lbouaraba/comfyui-krea2edit.git", edit_dir)
        edit_req = edit_dir / "requirements.txt"
        if edit_req.exists():
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(edit_req)], check=False)

    if install_white_chalk:
        wc_dir = custom_nodes / "Comfyui-K2-Editorial"
        try:
            clone_or_update("https://github.com/lingdongbudong/Comfyui-K2-Editorial.git", wc_dir)
            wc_req = wc_dir / "requirements.txt"
            if wc_req.exists():
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(wc_req)], check=False)
        except Exception as exc:
            print(f"[WARN] Could not install Comfyui-K2-Editorial (skipping): {exc}", flush=True)


def setup_drive_layout(comfy_dir: Path, drive_cache: Path, link_output: bool = True) -> Dict[str, Path]:
    subdirs = ["diffusion_models", "text_encoders", "vae", "loras", "checkpoints", "upscale_models"]
    cache_models = drive_cache / "models"
    paths: Dict[str, Path] = {}
    for sub in subdirs:
        p = cache_models / sub
        p.mkdir(parents=True, exist_ok=True)
        (comfy_dir / "models" / sub).mkdir(parents=True, exist_ok=True)
        paths[sub] = p

    drive_out = drive_cache / "output"
    drive_out.mkdir(parents=True, exist_ok=True)
    if link_output:
        comfy_out = comfy_dir / "output"
        if comfy_out.is_symlink() or comfy_out.is_file():
            comfy_out.unlink()
        elif comfy_out.is_dir():
            if not any(comfy_out.iterdir()):
                comfy_out.rmdir()
            else:
                shutil.move(str(comfy_out), str(drive_out / f"legacy_output_{int(time.time())}"))
        comfy_out.symlink_to(drive_out)

    yaml_text = f"""# Auto-generated by launch_krea2_colab.py
drive_krea2_cache:
    base_path: {cache_models.as_posix()}/
    diffusion_models: diffusion_models/
    text_encoders: text_encoders/
    vae: vae/
    loras: loras/
    checkpoints: checkpoints/
    upscale_models: upscale_models/
"""
    (comfy_dir / "extra_model_paths.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"[CACHE] Configured Drive cache at {cache_models}", flush=True)
    return paths


def build_download_manifest(
    precision: str,
    download_raw: bool,
    download_turbo: bool,
    download_turbo_lora: bool,
    download_edit: bool,
    download_anime_loras: bool,
    download_illustrious: bool = True,
    download_moss: bool = True,
) -> List[Dict[str, object]]:
    """Return list of downloads with optional multi-mirror fallback."""
    items: List[Dict[str, object]] = []

    if precision == "bf16":
        raw_file = "krea2_raw_bf16.safetensors"
        turbo_file = "krea2_turbo_bf16.safetensors"
        clip_file = "qwen3vl_4b_bf16.safetensors"
    elif precision == "int8_convrot":
        raw_file = "krea2_raw_int8_convrot.safetensors"
        turbo_file = "krea2_turbo_int8_convrot.safetensors"
        clip_file = "qwen3vl_4b_fp8_scaled.safetensors"
    else:  # fp8_scaled (default, recommended for L4 24GB)
        raw_file = "krea2_raw_fp8_scaled.safetensors"
        turbo_file = "krea2_turbo_fp8_scaled.safetensors"
        clip_file = "qwen3vl_4b_fp8_scaled.safetensors"

    if download_raw:
        items.append({
            "repo_id": "Comfy-Org/Krea-2",
            "repo_file": f"diffusion_models/{raw_file}",
            "category": "diffusion_models",
            "local_name": raw_file,
        })
    if download_turbo:
        items.append({
            "repo_id": "Comfy-Org/Krea-2",
            "repo_file": f"diffusion_models/{turbo_file}",
            "category": "diffusion_models",
            "local_name": turbo_file,
        })

    items.append({
        "repo_id": "Comfy-Org/Krea-2",
        "repo_file": f"text_encoders/{clip_file}",
        "category": "text_encoders",
        "local_name": clip_file,
    })
    items.append({
        "repo_id": "Comfy-Org/Krea-2",
        "repo_file": "vae/qwen_image_vae.safetensors",
        "category": "vae",
        "local_name": "qwen_image_vae.safetensors",
    })

    if download_turbo_lora:
        items.append({
            "repo_id": "Comfy-Org/Krea-2",
            "repo_file": "loras/krea2_turbo_lora_rank_64_bf16.safetensors",
            "category": "loras",
            "local_name": "krea2_turbo_lora_rank_64_bf16.safetensors",
        })

    if download_edit:
        for fname in (
            "krea2_general_edit_v2.safetensors",
            "krea2_identity_edit_v2.safetensors",
        ):
            items.append({
                "repo_id": "conradlocke/krea2-identity-edit",
                "repo_file": fname,
                "category": "loras",
                "local_name": fname,
            })

    if download_anime_loras:
        items.extend([
            {
                "repo_id": "ilkerzgi/krea-2-cel-shaded-daytime-anime-lora",
                "repo_file": "cel-shaded-daytime-anime-comfy.safetensors",
                "category": "loras",
                "local_name": "cel-shaded-daytime-anime-comfy.safetensors",
            },
            {
                "repo_id": "ilkerzgi/krea-2-neon-midnight-anime-lora",
                "repo_file": "neon-midnight-anime-comfy.safetensors",
                "category": "loras",
                "local_name": "neon-midnight-anime-comfy.safetensors",
            },
            {
                "repo_id": "Comfy-Org/Krea-2",
                "repo_file": "loras/krea2_retroanime.safetensors",
                "category": "loras",
                "local_name": "krea2_retroanime.safetensors",
            },
            {
                "repo_id": "Comfy-Org/Krea-2",
                "repo_file": "loras/krea2_style_reference.safetensors",
                "category": "loras",
                "local_name": "krea2_style_reference.safetensors",
            },
            {
                "repo_id": "Comfy-Org/Krea-2",
                "repo_file": "loras/krea2_darkbrush.safetensors",
                "category": "loras",
                "local_name": "krea2_darkbrush.safetensors",
            },
        ])

    if download_illustrious:
        items.append({
            "category": "checkpoints",
            "local_name": "wai_illustrious_sdxl.safetensors",
            "mirrors": [
                ("LyliaEngine/waiIllustriousSDXL_v170", "waiIllustriousSDXL_v170.safetensors"),
                ("SiE69/Illoustrious_Checkpoint_Collection", "waiNSFWIllustrious_v150.safetensors"),
                ("SiE69/Illoustrious_Checkpoint_Collection", "waiNSFWIllustrious_v140.safetensors"),
                ("TheReprinter/WAI-NSFW-illustrious-SDXL", "waiNSFWIllustrious_v12.safetensors"),
            ],
        })

    if download_moss:
        moss_unet = "moss_image_sft_bf16.safetensors" if precision == "bf16" else "moss_image_sft_int8_convrot.safetensors"
        items.extend([
            {
                "repo_id": "Comfy-Org/MOSS-Image",
                "repo_file": f"diffusion_models/{moss_unet}",
                "category": "diffusion_models",
                "local_name": moss_unet,
            },
            {
                "repo_id": "Comfy-Org/MOSS-Image",
                "repo_file": "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                "category": "text_encoders",
                "local_name": "qwen3.5_9b_int8_convrot.safetensors",
            },
            {
                "repo_id": "Comfy-Org/MOSS-Image",
                "repo_file": "vae/flux2-vae_small.safetensors",
                "category": "vae",
                "local_name": "flux2-vae_small.safetensors",
            },
        ])

    # Always include lightweight 4x-UltraSharp upscaler (~67MB) for workflow 07
    items.append({
        "category": "upscale_models",
        "local_name": "4x-UltraSharp.pth",
        "mirrors": [
            ("lokCX/4x-Ultrasharp", "4x-UltraSharp.pth"),
            ("Kim2091/UltraSharp", "4x-UltraSharp.pth"),
        ],
    })

    return items


def download_single_hf(item: Dict[str, object], target_dir: Path, hf_token: Optional[str] = None) -> Path:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    local_name = str(item["local_name"])
    category = str(item["category"])
    dest = target_dir / local_name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        size_gb = dest.stat().st_size / (1024 ** 3)
        print(f"[SKIP] {category}/{local_name} ({size_gb:.2f} GB cached)", flush=True)
        return dest

    mirrors = item.get("mirrors")
    if not mirrors:
        mirrors = [(str(item["repo_id"]), str(item["repo_file"]))]

    last_exc: Optional[Exception] = None
    for repo_id, repo_file in mirrors:  # type: ignore[union-attr]
        url = f"https://huggingface.co/{repo_id}/resolve/main/{repo_file}"
        print(f"[DOWNLOAD] {repo_id} :: {repo_file} -> {dest}", flush=True)
        try:
            from huggingface_hub import hf_hub_download

            downloaded_path = hf_hub_download(
                repo_id=repo_id,
                filename=repo_file,
                token=hf_token or None,
            )
            src = Path(downloaded_path).resolve()
            tmp_dest = dest.with_suffix(dest.suffix + ".part")
            if tmp_dest.exists():
                tmp_dest.unlink()
            shutil.copy2(src, tmp_dest)
            tmp_dest.replace(dest)
            size_gb = dest.stat().st_size / (1024 ** 3)
            print(f"[DONE] {category}/{local_name} ({size_gb:.2f} GB)", flush=True)
            return dest
        except Exception as exc:
            last_exc = exc
            print(f"[WARN] huggingface_hub failed ({exc}); trying aria2c fallback ...", flush=True)
            if shutil.which("aria2c") is not None:
                try:
                    aria_cmd = [
                        "aria2c",
                        "-x", "16",
                        "-s", "16",
                        "-k", "4M",
                        "--continue=true",
                        "--auto-file-renaming=false",
                        "-d", str(target_dir),
                        "-o", local_name,
                    ]
                    if hf_token:
                        aria_cmd += ["--header", f"Authorization: Bearer {hf_token}"]
                    aria_cmd.append(url)
                    run_cmd(aria_cmd, check=True)
                    size_gb = dest.stat().st_size / (1024 ** 3)
                    print(f"[DONE] {category}/{local_name} ({size_gb:.2f} GB)", flush=True)
                    return dest
                except Exception as aria_exc:
                    last_exc = aria_exc
                    print(f"[WARN] aria2c failed for {repo_id}: {aria_exc}", flush=True)

    raise RuntimeError(f"All mirrors failed for {local_name}: {last_exc}")


def copy_to_local_nvme(src: Path, dst: Path) -> None:
    if dst.exists() and src.exists() and dst.stat().st_size == src.stat().st_size:
        print(f"[LOCAL OK] {dst.name} already on local NVMe", flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[LOCAL SYNC] Copying {src.name} -> local NVMe ...", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    if shutil.which("rsync"):
        run_cmd(["rsync", "-ah", "--info=progress2", str(src), str(tmp)], check=True)
    else:
        shutil.copy2(src, tmp)
    tmp.replace(dst)


def install_workflows(comfy_dir: Path, custom_workflows_dir: Optional[Path] = None) -> None:
    wf_dir = comfy_dir / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    for fname, url in OFFICIAL_WORKFLOW_TEMPLATES.items():
        dest = wf_dir / fname
        try:
            urllib.request.urlretrieve(url, str(dest))
            print(f"[WORKFLOW] Downloaded {fname}", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not download {fname}: {exc}", flush=True)

    upstream_wf = comfy_dir / "custom_nodes" / "comfyui-krea2edit" / "workflows"
    if upstream_wf.exists():
        for src in upstream_wf.glob("*.json"):
            dst = wf_dir / f"krea2edit_upstream_{src.name}"
            shutil.copy2(src, dst)
            print(f"[WORKFLOW] Copied {dst.name}", flush=True)

    if custom_workflows_dir and custom_workflows_dir.exists():
        for src in custom_workflows_dir.glob("*.json"):
            dst = wf_dir / src.name
            shutil.copy2(src, dst)
            print(f"[WORKFLOW] Installed {dst.name}", flush=True)


def install_cloudflared() -> str:
    bin_path = Path("/usr/local/bin/cloudflared")
    if bin_path.exists():
        return str(bin_path)
    if shutil.which("cloudflared"):
        return shutil.which("cloudflared")  # type: ignore[return-value]
    print("[TUNNEL] Downloading cloudflared binary ...", flush=True)
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    urllib.request.urlretrieve(url, str(bin_path))
    os.chmod(bin_path, 0o755)
    return str(bin_path)


def wait_for_port(port: int, timeout: int = 180) -> bool:
    start = time.time()
    url = f"http://127.0.0.1:{port}/system_stats"
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def launch_comfyui_and_tunnel(comfy_dir: Path, port: int = 8188, tunnel_mode: str = "auto_multi") -> None:
    # Clean up stale ComfyUI / tunnel processes before starting so reruns never clash on port 8188
    for pattern in ("ComfyUI/main.py", "cloudflared tunnel", "free.pinggy.io"):
        subprocess.run(["pkill", "-f", pattern], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    time.sleep(1)

    comfy_cmd = [
        sys.executable,
        "main.py",
        "--listen", "0.0.0.0",
        "--port", str(port),
        "--preview-method", "auto",
        "--enable-cors-header", "*",
    ]
    print("[START] Launching ComfyUI (default smart VRAM offload for Qwen3-VL-4B) ...", flush=True)
    comfy_proc = subprocess.Popen(
        comfy_cmd,
        cwd=str(comfy_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def stream_comfy() -> None:
        assert comfy_proc.stdout is not None
        for line in comfy_proc.stdout:
            print(f"[ComfyUI] {line}", end="", flush=True)

    threading.Thread(target=stream_comfy, daemon=True).start()

    if not wait_for_port(port, timeout=180):
        print("[ERROR] ComfyUI did not respond on port 8188 within 180s.", flush=True)
        comfy_proc.terminate()
        sys.exit(1)

    print("\n" + "=" * 72, flush=True)
    print("ComfyUI 已就绪！推荐按 通道1 -> 通道2 -> 通道3 顺序点开（哪个快用哪个）：", flush=True)
    print("  • 01 / 01b : 电影级光影壁纸（Krea 2 RAW）", flush=True)
    print("  • 02 / 02b : 真人舞台照转暗黑二次元（Krea2Edit V2）", flush=True)
    print("  • 03       : 真人照转赛博朋克霓虹大片（二次元 / Ctrl+B 写实）", flush=True)
    print("  • 04       : 双底座混血主力（Krea 2 电影实景 -> Illustrious 纯血 Pixiv）", flush=True)
    print("  • 04b      : 反向混血（Illustrious 纯血 Pixiv -> Krea 2 电影打光）", flush=True)
    print("  • 05       : 极简防呆风格参考（Krea 2 Turbo 原配 8 步，偷参考图画风）", flush=True)
    print("  • 06       : MOSS 一采三层景深 -> Krea 2 Turbo 二采电影光影", flush=True)
    print("  • 07       : 一键 4K 高清重修放大（Krea 2 Turbo 低降噪 + 4x-UltraSharp）", flush=True)
    print("=" * 72 + "\n", flush=True)

    tunnel_procs: List[subprocess.Popen] = []

    if tunnel_mode in ("auto_multi", "pinggy"):
        if shutil.which("ssh") is not None:
            pinggy_proc = subprocess.Popen(
                [
                    "ssh", "-p", "443",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=30",
                    "-o", "ConnectTimeout=15",
                    "-T",
                    f"-R0:127.0.0.1:{port}",
                    "free.pinggy.io",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            tunnel_procs.append(pinggy_proc)
            pinggy_re = re.compile(r"https://[a-zA-Z0-9-]+\.[a-zA-Z0-9.-]*pinggy\.link")

            def stream_pinggy() -> None:
                assert pinggy_proc.stdout is not None
                announced = False
                for line in pinggy_proc.stdout:
                    m = pinggy_re.search(line)
                    if m and not announced:
                        announced = True
                        print("\n" + "=" * 72, flush=True)
                        print(f"[通道1 · Pinggy 推荐（不走 Cloudflare）] {m.group(0)}", flush=True)
                        print("=" * 72 + "\n", flush=True)
                    elif any(k in line.lower() for k in ("error", "failed", "refused", "permission")):
                        print(f"[pinggy] {line}", end="", flush=True)

            threading.Thread(target=stream_pinggy, daemon=True).start()
        else:
            print("[WARN] 未找到 ssh 命令，跳过 Pinggy 通道。", flush=True)

    if tunnel_mode in ("auto_multi", "colab_proxy"):
        try:
            from google.colab import output as colab_output  # type: ignore

            proxy_url = colab_output.eval_js(f"google.colab.kernel.proxyPort({port})")
            print("\n" + "=" * 72, flush=True)
            print(f"[通道2 · Colab 原生直连（不走第三方）] {proxy_url}", flush=True)
            colab_output.serve_kernel_port_as_window(port, anchor_text="点击打开 ComfyUI（通道2 · Colab 原生直连）")
            print("=" * 72 + "\n", flush=True)
        except Exception as exc:
            print(f"[WARN] Colab 原生直连不可用（非 Colab 环境或被拦截）: {exc}", flush=True)

    if tunnel_mode in ("auto_multi", "cloudflared"):
        cf_bin = install_cloudflared()
        cf_proc = subprocess.Popen(
            [cf_bin, "tunnel", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        tunnel_procs.append(cf_proc)
        url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

        def stream_tunnel() -> None:
            assert cf_proc.stdout is not None
            announced = False
            for line in cf_proc.stdout:
                m = url_re.search(line)
                if m and not announced:
                    announced = True
                    print("\n" + "=" * 72, flush=True)
                    print(f"[通道3 · Cloudflared HTTP/2 备用] {m.group(0)}", flush=True)
                    print("=" * 72 + "\n", flush=True)
                elif any(k in line for k in ("ERR", "failed", "error")):
                    print(f"[cloudflared] {line}", end="", flush=True)

        threading.Thread(target=stream_tunnel, daemon=True).start()

    if tunnel_mode == "localtunnel":
        if shutil.which("npx") is None:
            run_cmd(["apt-get", "install", "-y", "-qq", "nodejs", "npm"], check=False)
        lt_proc = subprocess.Popen(
            ["npx", "--yes", "localtunnel", "--port", str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        tunnel_procs.append(lt_proc)

        def stream_lt() -> None:
            assert lt_proc.stdout is not None
            for line in lt_proc.stdout:
                print(f"[localtunnel] {line}", end="", flush=True)

        threading.Thread(target=stream_lt, daemon=True).start()

    try:
        comfy_proc.wait()
    except KeyboardInterrupt:
        print("\n[STOP] Shutting down ComfyUI and tunnels ...", flush=True)
    finally:
        for tp in tunnel_procs:
            if tp.poll() is None:
                tp.terminate()
        if comfy_proc.poll() is None:
            comfy_proc.terminate()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab launcher for ComfyUI + Krea 2 anime workflows")
    p.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    p.add_argument("--drive-cache", type=Path, default=Path("/content/drive/MyDrive/ComfyUI_Krea2_Cache"))
    p.add_argument("--precision", choices=["auto", "fp8_scaled", "bf16", "int8_convrot"], default="auto")
    p.add_argument("--no-raw", action="store_true", help="Skip downloading Krea 2 RAW base model")
    p.add_argument("--download-turbo", action="store_true", help="Deprecated no-op (Krea 2 Turbo is now downloaded by default)")
    p.add_argument("--no-turbo", action="store_true", help="Skip downloading standalone Krea 2 Turbo UNET (~13.1GB FP8)")
    p.add_argument("--no-turbo-lora", action="store_true", help="Skip krea2_turbo_lora_rank_64_bf16.safetensors")
    p.add_argument("--no-edit", action="store_true", help="Skip comfyui-krea2edit custom node & V2 Edit LoRAs")
    p.add_argument("--no-anime-loras", action="store_true", help="Skip anime style LoRAs")
    p.add_argument("--no-illustrious", action="store_true", help="Skip WAI-Illustrious SDXL Pixiv checkpoint (~6.5GB)")
    p.add_argument("--no-moss", action="store_true", help="Skip MOSS-Image 5B models for workflow 06")
    p.add_argument("--no-white-chalk", action="store_true", help="Skip lingdongbudong/Comfyui-K2-Editorial node")
    p.add_argument("--copy-to-local", action="store_true", help="Copy active cached models from Drive to local NVMe SSD")
    p.add_argument("--workflows-dir", type=Path, default=Path(__file__).resolve().parent / "workflows")
    p.add_argument("--tunnel", choices=["auto_multi", "cloudflared", "pinggy", "localtunnel", "colab_proxy", "none"], default="auto_multi")
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--no-launch", action="store_true", help="Install & download only, do not start server")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gpu_name, vram_gb = detect_gpu()
    precision = choose_precision(args.precision, gpu_name, vram_gb)
    print(f"[GPU] {gpu_name} | VRAM: {vram_gb:.1f} GB | Active Precision: {precision}", flush=True)

    ensure_apt_tools()
    ensure_python_packages()
    install_comfyui(
        args.comfy_dir,
        install_krea2edit=not args.no_edit,
        install_white_chalk=not args.no_white_chalk,
    )
    cache_paths = setup_drive_layout(args.comfy_dir, args.drive_cache, link_output=True)

    manifest = build_download_manifest(
        precision=precision,
        download_raw=not args.no_raw,
        download_turbo=not args.no_turbo,
        download_turbo_lora=not args.no_turbo_lora,
        download_edit=not args.no_edit,
        download_anime_loras=not args.no_anime_loras,
        download_illustrious=not args.no_illustrious,
        download_moss=not args.no_moss,
    )

    for item in manifest:
        cat = str(item["category"])
        lname = str(item["local_name"])
        cached_path = download_single_hf(item, cache_paths[cat], hf_token=args.hf_token or None)
        if args.copy_to_local:
            local_dst = args.comfy_dir / "models" / cat / lname
            copy_to_local_nvme(cached_path, local_dst)

    install_workflows(args.comfy_dir, custom_workflows_dir=args.workflows_dir)

    if not args.no_launch:
        launch_comfyui_and_tunnel(args.comfy_dir, port=args.port, tunnel_mode=args.tunnel)
    else:
        print("[READY] Setup completed (--no-launch specified).", flush=True)


if __name__ == "__main__":
    main()
