<p align="center"><img src="docs/static/images/banner.svg" width="100%" alt="Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Models"></p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/English-f6e6c8?style=flat-square" alt="English"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-d9861c?style=flat-square" alt="简体中文"></a>
</p>

<p align="center">
  <a href="https://ernie-research.github.io/Beers/"><img src="https://img.shields.io/badge/Project-Page-d9861c?style=for-the-badge&labelColor=2a1708" alt="项目主页"></a>
  <a href="https://arxiv.org/pdf/2612.03216"><img src="https://img.shields.io/badge/Paper-arXiv-6b3e1a?style=for-the-badge&labelColor=2a1708" alt="论文"></a>
  <a href="#模型权重"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-on%20Hugging%20Face-f2b544?style=for-the-badge&labelColor=2a1708" alt="Hugging Face 权重"></a>
</p>

## <img src="docs/static/images/readme/n01.svg" height="32" align="absmiddle">最新动态

- **[2026.11]** 开源训练代码。
- Base、CPT 和 SFT 模型权重正在上传到 Hugging Face，详见[模型权重](#模型权重)中的链接。

## <img src="docs/static/images/readme/n02.svg" height="32" align="absmiddle">简介

<p align="center"><a href="https://ernie-research.github.io/Beers/"><img src="docs/static/images/cases_marquee.svg" width="100%" alt="Beers 生成的图像"></a></p>

<p align="center"><img src="docs/static/images/architecture.png" width="100%"></p>

## <img src="docs/static/images/readme/n03.svg" height="32" align="absmiddle">模型权重

Base、CPT 和 SFT checkpoint 正在上传到 Hugging Face。

<p align="center">
  <a href="https://huggingface.co/ernie-research/Beers-base"><img src="docs/static/images/readme/card_base_zh.svg" width="32%" alt="Base model"></a>
  <a href="https://huggingface.co/ernie-research/Beers-CPT"><img src="docs/static/images/readme/card_cpt_zh.svg" width="32%" alt="CPT model"></a>
  <a href="https://huggingface.co/ernie-research/Beers-SFT"><img src="docs/static/images/readme/card_sft_zh.svg" width="32%" alt="SFT model"></a>
</p>


## <img src="docs/static/images/readme/n04.svg" height="32" align="absmiddle">快速开始

### 安装

需要带 PyTorch 和 NVIDIA Transformer Engine 的 CUDA GPU 环境，NGC PyTorch 容器自带这两者。

```bash
git clone https://github.com/<user>/<repo>.git && cd <repo>
pip install -r requirements.txt
```

Megatron-Bridge 和 Megatron-LM 以源码形式放在 `3rdparty/` 下，包含本项目依赖的修改，
请不要替换成上游的 pip 包。正式训练建议安装 FlashMask，详见
[docs/TRAINING.md](docs/TRAINING.md#flashmask-recommended-for-real-training)。

### 推理

推理代码已随模型权重一起发布：[模型权重](#模型权重)中的每个 Hugging Face 仓库都带有
`run.py` 推理脚本，用法见各仓库的 model card。

### 训练

<p align="center"><img src="docs/static/images/readme/pipeline_zh.svg" width="100%" alt="Qwen3-VL-4B → Stage 1 → Stage 2 → Stage 3 (Base) → Stage 4 (CPT) → Stage 5 (SFT)"></p>

**1. 准备主干模型。** 下载 Qwen3-VL-4B-Instruct 并转换为 Megatron 格式：

```bash
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --local-dir pretrained/Qwen3-VL-4B-Instruct
bash scripts/convert_hf_to_megatron.sh pretrained/Qwen3-VL-4B-Instruct \
                                       pretrained/Qwen3-VL-4B-Instruct-megatron
```

**2. 准备数据。** 把 JSONL 标注和本地图片转换成 Energon 数据集，再用 Metadataset YAML
描述每个数据流（格式见 [docs/DATA.md](docs/DATA.md)）：

```bash
python tools/build_energon_dataset.py --input t2i.jsonl --image-root /data/images \
    --task-type generation --output-dir /data/datasets/my_t2i
cp recipe/transfusion/probs/generation.example.yaml recipe/transfusion/probs/generation.yaml
python tools/check_dataset.py --data-config recipe/transfusion/probs/generation.yaml \
    --stream generation --hf-path pretrained/Qwen3-VL-4B-Instruct
```

**3. 分阶段训练。** 每个阶段一个配置文件，位于 `recipe/transfusion/conf/hi-umm/`
（`stage1.yaml` → `stage2.yaml` → `stage3.yaml` → `stage4.yaml` / `stage4-edit.yaml`
→ `stage_sft.yaml`）。

```bash
# 单机，使用所有可见 GPU
CONFIG_FILE=recipe/transfusion/conf/hi-umm/stage1.yaml bash scripts/train.sh

# 多机：每台机器运行同样的命令，NODE_RANK 各不相同
NNODES=4 NODE_RANK=0 MASTER_ADDR=<rank-0 host> \
CONFIG_FILE=recipe/transfusion/conf/hi-umm/stage1.yaml bash scripts/train.sh
```

任何配置项都可以在命令行覆盖，例如
`bash scripts/train.sh train.train_iters=100 dataset.seq_length=2048`。

**4. 导出为 Hugging Face 格式。**

```bash
python recipe/transfusion/export_transfusion_ckpt.py \
    --megatron-path outputs/hi-umm-stage4 --hf-path exports/hi-umm-stage4-hf
```

完整说明见 [docs/TRAINING.md](docs/TRAINING.md)（英文），包括阶段配置表、断点续训与
进入下一阶段的区别、单卡冒烟测试和硬件注意事项。

## <img src="docs/static/images/readme/n05.svg" height="32" align="absmiddle">To-Do List

<p>
<img src="docs/static/images/readme/todo_done.svg" height="26" align="absmiddle">&nbsp; <b>训练代码</b><br>
<img src="docs/static/images/readme/todo_done.svg" height="26" align="absmiddle">&nbsp; <a href="https://huggingface.co/ernie-research/Beers-base">Base model 权重</a> <sub>（Stage 3 之后）</sub><br>
<img src="docs/static/images/readme/todo_done.svg" height="26" align="absmiddle">&nbsp; <a href="https://huggingface.co/ernie-research/Beers-CPT">CPT model 权重</a> <sub>（Stage 4 之后）</sub><br>
<img src="docs/static/images/readme/todo_done.svg" height="26" align="absmiddle">&nbsp; <a href="https://huggingface.co/ernie-research/Beers-SFT">SFT model 权重</a> <sub>（Stage 5 之后）</sub><br>
<img src="docs/static/images/readme/todo_done.svg" height="26" align="absmiddle">&nbsp; <a href="#推理">推理代码</a><br>
<img src="docs/static/images/readme/todo_done.svg" height="26" align="absmiddle">&nbsp; <a href="https://arxiv.org/pdf/2612.03216">论文</a>
</p>

## <img src="docs/static/images/readme/n06.svg" height="32" align="absmiddle">致谢

Beers 基于 [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) 构建，使用
[Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)、
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 和
[Megatron-Energon](https://github.com/NVIDIA/Megatron-Energon) 训练，
稀疏注意力 mask 的 kernel 来自 [FlashMask](https://github.com/PaddlePaddle/FlashMask)。
感谢这些项目的作者开源他们的工作。

## <img src="docs/static/images/readme/n07.svg" height="32" align="absmiddle">联系我们

有问题或发现 bug，欢迎提交 [GitHub issue](https://github.com/<user>/<repo>/issues)，
也可以发邮件到 `<email>`。

## <img src="docs/static/images/readme/n08.svg" height="32" align="absmiddle">引用

如果 Beers 对你的研究有帮助，欢迎引用：

```bibtex
@article{beers2026,
  title   = {Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model},
  author  = {Zhang, Yiqian and Hao, Xiangzhao and Song, Yi and Zhang, Yichen and Zhang, Zhenyu and Wang, Shijie and Miao, Jiaxu and Wang, Shuohuan and Yu, Jun and Yan, Junchi},
  journal = {arXiv preprint arXiv:2612.03216},
  year    = {2026}
}
```

## <img src="docs/static/images/readme/n09.svg" height="32" align="absmiddle">许可证

`3rdparty/Megatron-Bridge`（含 Megatron-LM）是 NVIDIA 项目的修改版，遵循其 Apache-2.0 许可证。

<p align="center"><img src="docs/static/images/readme/footer_band.svg" width="100%" alt="Cheers for open source!"></p>
