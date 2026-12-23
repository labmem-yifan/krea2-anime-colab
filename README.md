# Krea 2 Anime ComfyUI (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/labmem-yifan/krea2-anime-colab/blob/main/Krea2_Anime_ComfyUI_Colab.ipynb)

基于 **Krea 2（RAW / Turbo + Qwen3-VL-4B + qwen_image_vae）** 的 **Google Colab · ComfyUI** 二次元出图一键环境，自动适配 **L4 24GB（FP8 Scaled）** 与 **A100 40GB/80GB（BF16）**，并支持将大模型与成图持久化缓存到 Google Drive。

## 核心画风与工作流

1. **文生图 · 电影级高光影二次元壁纸**
   - `01_t2i_cinematic_anime_raw_turbo_hybrid.json`（推荐日常主力）：`Krea 2 RAW` + `krea2_turbo_lora_rank_64_bf16` 混合采样（14 steps / CFG 2.2），兼顾光学逆光冷暖反差、负向词抗塑料感与出图速度。
   - `01b_t2i_cinematic_anime_raw_to_turbo_2stage.json`（双阶段进阶）：RAW 构图光学打光 → Turbo 6 步（`denoise=0.30`）细节抛光。
2. **图生图 · 真人舞台照转暗黑二次元**
   - `02_i2i_stage_photo_to_dark_anime_krea2edit.json`（推荐主力）：基于 `comfyui-krea2edit` V2 + `krea2_general_edit_v2.safetensors` + `neon-midnight-anime-comfy.safetensors`，保留原图构图、姿势、乐器、灯光与神态辨识度。
   - `02b_i2i_stage_photo_native_fallback.json`（零自定义节点备选）：纯原生 `VAEEncode` + `KSampler` 图生图方案。
3. **图生图 · 赛博朋克霓虹大片**
   - `03_i2i_photo_to_cyberpunk_krea2edit.json`：基于 `comfyui-krea2edit` V2，默认赛博二次元高锋芒（`neon-midnight` `0.45`，冷白通透肤色 + 青/品红双色霓虹逆光）；屏蔽画风 LoRA（`Ctrl+B`）即可切换电影写实赛博大片。
4. **双底座混血 · 纯血 Pixiv × 电影实景（推荐王炸）**
   - `04_t2i_krea2_x_illustrious_pixiv_2stage.json`（主力）：`Krea 2 RAW` 生成真实电影光影与空间透视（电车玻璃反光、过曝逆光）→ `WAI-Illustrious SDXL` 二阶段洗成 100% 纯血 Pixiv 顶流二次元，彻底告别宫崎骏味。
   - `04b_t2i_illustrious_to_krea2_relight.json`（反向王炸）：先用 `WAI-Illustrious` 锁死原著角色神态与纯血 Pixiv 脸 → `Krea 2 RAW` 低降噪（`denoise=0.34`）打上真实电影光学逆光与材质反射。
5. **极简防呆 · Krea 2 Turbo 风格参考**
   - `05_t2i_krea2_turbo_style_ref_clean.json`：零子图平铺工作流，锁死原配 `krea2_turbo_fp8_scaled.safetensors` + `8 steps / CFG 1.0`，杜绝 RAW/Turbo 错配雪花噪点。
6. **三层景深 · MOSS-Image → Krea 2 混血**
   - `06_t2i_moss_to_krea2_2stage.json`：`MOSS-Image SFT (5B)` 原生中文「前景/中景/背景」三层景深构图 → `Krea 2 Turbo` + `krea2_darkbrush (0.25)` 8 步电影光影重修；并自动安装 `Comfyui-K2-Editorial`（白垩光提示词装配节点）。
7. **一键 4K 高清重修放大**
   - `07_upscale_4k_krea2_refine.json`：纯原生节点，`Krea 2 Turbo` 低降噪（`denoise=0.22`）细节重修 + `4x-UltraSharp` 超分直出真 4K（`3840×2160`）无损 PNG 壁纸。

## 仓库文件结构

| 文件 | 说明 |
| :--- | :--- |
| `Krea2_Anime_ComfyUI_Colab.ipynb` | 一键 Colab 笔记本（表单点选即可运行，内嵌全部 4 套定制工作流） |
| `launch_krea2_colab.py` | 独立 Python 启动脚本（支持 CLI 参数与本地/云端复用） |
| `workflows/01_t2i_cinematic_anime_raw_turbo_hybrid.json` | 目标一主力：RAW + Turbo LoRA 混合采样电影级壁纸工作流 |
| `workflows/01b_t2i_cinematic_anime_raw_to_turbo_2stage.json` | 目标一进阶：RAW → Turbo 双阶段工作流 |
| `workflows/02_i2i_stage_photo_to_dark_anime_krea2edit.json` | 目标二主力：Krea2Edit V2 真人舞台照转暗黑二次元工作流 |
| `workflows/02b_i2i_stage_photo_native_fallback.json` | 目标二备选：纯原生 ComfyUI 图生图工作流 |
| `workflows/03_i2i_photo_to_cyberpunk_krea2edit.json` | 目标三：Krea2Edit V2 赛博朋克霓虹大片工作流（支持二次元/写实双模式） |
| `workflows/04_t2i_krea2_x_illustrious_pixiv_2stage.json` | 双底座混血主力：Krea 2 电影实景光影 → WAI-Illustrious 纯血 Pixiv 精修 |
| `workflows/04b_t2i_illustrious_to_krea2_relight.json` | 反向混血版：WAI-Illustrious 纯血 Pixiv → Krea 2 低降噪电影逆光重打光 |
| `workflows/05_t2i_krea2_turbo_style_ref_clean.json` | 极简防呆风格参考：平铺无子图，锁死 Turbo + 8 步 / CFG 1.0 |
| `workflows/06_t2i_moss_to_krea2_2stage.json` | MOSS-Image 5B 一采中文三层景深 → Krea 2 Turbo 二采电影光影 |
| `workflows/07_upscale_4k_krea2_refine.json` | 一键 4K 高清重修放大（Krea 2 Turbo 低降噪 + 4x-UltraSharp） |

## Colab 快速上手（4 步）

1. 点击顶部 **Open In Colab** 徽章直接打开笔记本。
2. 菜单栏选择 **代码执行程序 → 更改运行时类型 → L4 GPU**（最省 Compute Units）。
3. 从上到下依次运行第 `0` ~ `5` 格（第 0 格授权 Google Drive；首次第 3 格会把模型缓存到 `MyDrive/ComfyUI_Krea2_Cache/`，后续启动自动跳过下载）。
4. 点开第 5 格输出的三通道链接（优先 **通道1 Pinggy** 或 **通道2 Colab 原生直连**，备用 **通道3 Cloudflared HTTP/2**），在左侧 **Workflows** 中打开 `01` ~ `07` 任意工作流即可出图。成图自动同步到 `MyDrive/ComfyUI_Krea2_Cache/output/`。

> **防断连提示**：首次从 GitHub 打开请先点 **「复制到云端硬盘」** 并在 L4 运行时设置中开启「后台执行」；代理请手动固定在美国/日本/新加坡节点（避开香港节点或自动测速）。

## 显卡与精度建议

- **L4 24GB（Ada Lovelace，推荐首选）**：保持 `PRECISION_MODE = "auto"`，自动选用 `fp8_scaled`（`krea2_raw_fp8_scaled` ~13.1 GB + `qwen3vl_4b_fp8_scaled` ~5.24 GB + `qwen_image_vae` ~0.3 GB），默认动态卸载策略稳定运行。
- **A100 40GB / 80GB（Ampere）**：`auto` 自动切换 `bf16` 无损精度；也可手动选择 `int8_convrot` 节省显存与 Drive 空间。

> 不用时记得在 Colab 菜单选择 **断开连接并删除运行时**，避免持续消耗 Compute Units。
