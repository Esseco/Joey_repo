# Joey_repo

极简双包材料计算仓库：仅保留 **2 个独立可按需安装的小包**，既消除重复代码，又避免 Conda 深度学习环境撞库。

**MLIP 作业精度约定。** 任务未明确指定精度时，在运行配置中使用 **FP32（`float32`）**。任务或集群规范明确指定精度时，按该要求配置。

| 包名 | 职责 | 核心依赖 | 安装命令（Git） |
|---|---|---|---|
| [`mat-core`](mat-core/README.md) | 晶体结构、去重、超胞、表面 Slab、电化学容量、相图与 $E_{\text{hull}}$、O/P/OP 相分类、VASP 输入输出与训练集导出 | `pymatgen`, `ase`, `numpy`, `scipy`, `pandas`（**零深度学习依赖**） | `pip install --no-deps "git+<repo>#subdirectory=mat-core"` |
| [`mlip-kit`](mlip-kit/README.md) | MLIP 主动学习（MLIP 特征 + 几何/CrystalNN 特征、DIRECT/FPS/k-means++、QBC、Weight、微扰/MC 生成器、外推监控）+ 统一 Calculator、弛豫、动力学 MD、NEB、MSD/MDA/DXR 传输与筛选 | `ase`, `numpy`, `scipy`, `scikit-learn`, `pandas`（**所有 MLIP 后端懒加载**） | `pip install --no-deps "git+<repo>#subdirectory=mlip-kit"` |
