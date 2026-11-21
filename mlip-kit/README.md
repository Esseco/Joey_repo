# mlip-kit

MLIP 一体化工具包，核心仅依赖 `ase`、`numpy`、`scipy`、`scikit-learn`、`pandas`，所有 MLIP 后端（MACE / CHGNet / M3GNet / SevenNet / ORB / GRACE / NequIP / NEP）均为运行时懒加载，支持在任意 conda 环境中 `--no-deps` 安装。

## 模块结构

### 1. `mlip_kit.al`（主动学习与特征）
- `mlip_features`：MLIP 特征提取（MACE / CHGNet / M3GNet + `.npz` 缓存）
- `physics_features`：物理特征提取（几何特征 + CrystalNN 配位指纹 `extract_features`）
- `samplers`：特征空间采样（DIRECT / FPS / k-means++）
- `qbc`：委员会不确定性评估（`CommitteeEvaluator`, `QBCResult`）
- `feature_weights`：特征空间权重（`UniformWeight`, `GaussianKDEWeight`, `DistanceToLabeledWeight`, `QBCWeight`, `CompositeWeight`）
- `generators`：结构生成（微扰 `PerturbGenerator`、弛豫 `RelaxGenerator`、MC 交换 `MCGenerator`）
- `monitoring`：外推与遗忘监控（`collapse_monitor`, `forgetting`）

### 2. `mlip_kit.md`（MLIP 推理、动力学与传输）
- `calculators` & `model_config` & `nep`：统一 Calculator 工厂（7 种后端懒加载）
- `relax`：变胞/固定晶胞弛豫（`MLIPRelaxer`, `mace_relax`, `sevennet_relax`, `pre_relax`）
- `dynamics`：NVT/NPT 动力学与运行器（`run_md`, `run_mlip_md`, `MDRunner`, `MDConfig`）
- `transport`：MSD 与离子传输（pymatgen `MP_MSD`, DXR `DXR_MSD`, `calculate_msd`, `fit_diffusion`, `jumps`, `uncertainty`, `framework`, `diagnostics`）
- `neb`：NEB 过渡态计算
- `screening` & `benchmark`：高通量筛选工作流与多势函数基准测试

## 安装（防撞库）

```bash
pip install --no-deps -e .
```
