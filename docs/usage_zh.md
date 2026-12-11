# 使用说明

本代码包对应当前论文的原始 GR 方法，提供点云定向、曲面重建接口、主表与解析曲面结果核对。
英文 README 包含完整安装与参数说明。

## 快速运行

在代码包根目录创建环境并安装 CPU 版本：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python examples/make_sphere.py outputs/sphere.npy --points 512
gr-orient outputs/sphere.npy outputs/sphere_gr.npz --preset demo --checkpoint --ply
```

运行真实数据的论文参数时，先安装与显卡及驱动兼容的 CUDA 版 PyTorch，
再安装 `python -m pip install ".[gpu]"`：

```bash
gr-orient data/model.npy outputs/model_gr.npz --preset paper --device cuda:0 --checkpoint --ply
```

`paper` 使用论文中的 64 个锚点、层次 GPU 后端和最多 60 次 LSQR 迭代。
`demo` 为小规模 CPU 示例参数。输入支持 NPY、含 `points` 的 NPZ、XYZ/TXT；
PLY 输入需要额外安装 `pip install ".[ply]"`。

输出 NPZ 保存点坐标、单位法向、加权向量和有效性标记；JSON 保存参数、哈希、
环境和残差记录。`--checkpoint` 每 20 次迭代及最后一次检查时保存中间结果。
这些文件可用于向量热启动，不能恢复完整的 Krylov 迭代状态。

## 曲面重建

另行安装上游 PoissonRecon 可执行程序，随后运行：

```bash
gr-reconstruct outputs/model_gr.npz outputs/model_mesh.ply \
  --poisson /path/to/PoissonRecon --depth 10 --point-weight 2 --threads 8
```

代码包不附带 PoissonRecon 二进制或第三方点云数据。重建接口保存原始曲面，
论文中曲面指标采用的最小退化面清理规则见 `docs/benchmark.md`。

## 主表核对

```bash
python scripts/summarize_benchmark.py --check
python scripts/build_paper_tables.py --check
python -m unittest discover -s tests -v
```

汇总脚本从 187 个模型的 748 条已存记录计算 G3R／GR 的 clean/noisy 指标，
包括 PCO、CD 与采样 Hausdorff 距离 HD_K。表格脚本另核对 9 类解析配置的
18 组结果，并检查两张论文表格的数值、倍率、精度及加粗。
使用 `python scripts/build_paper_tables.py --write` 可以重建表格数值。
这些命令复核已保存的记录，不会重新运行完整数据集实验。

## 当前论文

[论文 PDF](../paper/GR_SIIMS.pdf) 与 [LaTeX 源码说明](../paper/README.md) 已包含在代码包中。
论文为 24 页，实验比较 G3R 与原始 GR，解析曲面位于实验部分开头。
Table 1 的 CD 与 HD 使用 10^4 倍率并保留两位小数，满分 PCO 显示为 100。
正文不含可见分号。运行下面的命令可编译论文：

```bash
cd paper/latex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

## GitHub 仓库

仓库地址为 https://github.com/shizqi/Green-reciprocal 。可使用以下命令下载：

```bash
git clone https://github.com/shizqi/Green-reciprocal.git
cd Green-reciprocal
```

`.gitignore` 已排除环境、缓存和运行输出。
`.github/workflows/tests.yml` 提供 CPU 自动检查，运行状态可在仓库的 Actions 页面查看。

本项目原始 GR 代码采用 [MIT 许可证](../LICENSE)，版权归属为
Copyright (c) 2026 Zuoqiang Shi。第三方软件和数据遵循各自的许可证。
