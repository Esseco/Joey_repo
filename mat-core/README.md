# mat-core

材料结构、表面 Slab、相图凸包能与 VASP 全流程基础包，仅依赖 `pymatgen` / `ase` / 基础科学计算库，**零深度学习框架依赖**。

## 模块结构

- `mat_core.struct`：
  - `core`：结构去重（`deduplicate*`）、超胞矩阵（`get_supercell_matrices`）、Wyckoff、理论容量/形成能、ESGS/NEB 枚举、轨迹/NET IO。
  - `analysis`：渗流通道、空间容量、骨架完整性检查（`check_structure`）、八面体畸变（可选 `octadist`）。
  - `chemistry`：阴离子环境、可移动离子窗口、氧化还原容量约束、组分筛选。
  - `layered`：O / P / OP 相分类（`classify_layered_phase`）、O3/P3 相变、层状相图与电压。
  - `surface`：表面固定（`SurfaceFixer`）、Slab 构造（`LOSlabProcessor`）、对称性删原子。
  - `phasediagram`：凸包能（`ehull`）、相图误差/IoU 评估（`metrics`）、绘图（`plotting`）。
- `mat_core.vasp`：`inputs`、`results`、`structures`、`workflows`、`static_workflow`、`export`（`vasp_to_chgnet_json`, `vasp_to_xyz`）。

## 安装（防撞库）

```bash
pip install --no-deps -e .
```
