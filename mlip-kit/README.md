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

## MD 零跳跃早停和扩散不确定度

自动筛选默认在 **20 ps 生产段**检查 GEMDAT 位点跳跃。位点映射达到覆盖率要求且有效跳跃为零时，
停止 MD，状态为 `zero_hops_upper_bound`，直接报告 $D$ 和 Nernst–Einstein 电导率的单侧 95% 上限，
并跳过该检查点的 MSD 拟合和 kinisi。预检查段不计入。`StopCriteria.no_jump_stop_ps` 可调整检查时间。

上限用 $-\ln(0.05)$ 除以有效映射的离子总观测时间估计跳跃率，再按代表性跳距、`axes` 维数、
当前晶胞体积、温度和离子电荷换算。计算假设跳跃为平稳的独立泊松事件，并采用无关联随机游走和
Nernst–Einstein 关系。每次限值的输入与结果写入检查报告和 `results/summary.json` 的
`zero_hop_upper_bounds`，历史 `summary.csv` 和 `results/summary.csv` 也保存上限。位点映射不足时继续常规判断。

### kinisi 拟合

在独立的 NumPy ≥ 2 后处理环境中安装 `kinisi>=2.1,<3` 和 `mlip-kit`。
将固定晶胞、连续坐标、等间隔保存的生产轨迹传给现有入口：

```python
from mlip_kit.md.transport import analyze_diffusion_uncertainty

result = analyze_diffusion_uncertainty(
    "md.traj", species="Li", frame_interval_ps=0.1,
    fit_start_ps=2.0, fit_end_ps=20.0, temperature_K=800,
    volume_A3=64000,  # 改为实际轨迹晶胞体积
)
```

- `msd_lag_times_ps`、`msd_A2`、`msd_variance_A4` 按 kinisi 实际采用的滞后时间对齐，单位分别为 ps、Å²、Å⁴。无法估计的逐点方差为 `None`。
- `diffusion_variance_cm4_s2` 是自扩散系数后验样本的二阶中心矩，单位为 (cm²/s)²，可和已有的 95% 可信区间一起读取。若扩散估计未解析，该字段为 `None`。后验以选定拟合窗和 kinisi 协方差模型为条件。
- 筛选时启用 `uncertainty_on_stop=True` 后，接受的生产检查会把完整结果写入检查报告，根目录的 `summary.csv` 记录 D 方差。

## Weight FPS

每一步选择 `weight * distance ** distance_power` 最大的候选。距离取到已有参考和本批已选点的最近欧氏距离，每次选点后更新。没有参考时先按权重选。

当原始分数或总和超出浮点范围时，`mlip_kit.al.samplers.base.distance_selection_scores` 按比例缩放后再排序或归一化。此时表中的 `relative_weighted_score` 用于比较同一轮的相对大小，`weighted_score` 保留原始量纲，可能上溢或下溢。

```python
from mlip_kit.al import FPSSampler, KMeansPlusPlusSampler

sampler = FPSSampler(distance_power=1.0)
result = sampler.select(
    {"near": [0.2], "far": [0.6]}, labeled={"ref": [0.0]},
    weights={"near": 0.9, "far": 0.2}, n_select=1,
)
# 需要 QBC 门槛时使用相同的确定性评分
sampler_qbc = KMeansPlusPlusSampler(
    mode="fps", distance_power=1.0, qbc_thresholds_mev=(3, 30)
)
```

权重由调用方提供，省略时均为 1。默认距离指数为 2，接受有限非负数。减小指数可减弱距离对排序的影响，0 表示仅按权重排序，包括距离为零的候选。上例指数为 1 时选 near，改为 2 时选 far。`result.all_weights_df["weighted_score"]` 记录相对初始参考集的得分，后续各步会重新计算距离。

### 至少采 100 帧，再按力不确定性停止

```python
from mlip_kit.al import FPSSampler, SamplingBatch

batch = SamplingBatch(
    FPSSampler(distance_power=0.5),
    min_count=100,
    min_force_std_mev_a=10,
    force_metric="force_std_mean",  # 也可用 force_std_max
)
result = pipeline.run_batched(structures=candidates, batches=[batch])
first = result.batches[0]
print(first.stop_reason, first.trigger_id, first.trigger_force_std_mev_a)
```

给 pipeline 配置 `qbc_evaluator`。排序仍用自定义权重，停止使用原始力分歧（eV/Å 转 meV/Å）。
前 100 帧不检查停止阈值。之后下一提名低于 10 就停，等于 10 继续。触发帧留给后续批次。
未设 `max_count` 时最多采到候选耗尽。候选不足时不补齐。提名顺序不保证力分歧递减，剩余池可能仍有高分歧帧。
同时指定 `min_weight` 时，任一条件触发即停。KMeans++ 的 QBC 预筛会先限制候选资格。

已有逐帧数据时可直接传入停止函数。这里 `sigma` 按字符串 ID 存储原始 eV/Å 值。

```python
result = FPSSampler(distance_power=0.5).select(
    features, weights=weights, n_select=None,
    stop_before=lambda sid, count: count >= 100 and sigma[sid] < 0.010,
)
```

## 分批采样

```python
from mlip_kit.al import ActiveLearningPipeline, DIRECTSampler, KMeansPlusPlusSampler, SamplingBatch

pipeline = ActiveLearningPipeline(featurizer=featurizer, weight_fn=weight_fn)
result = pipeline.run_batched(
    structures=candidates,
    labeled_structures=existing_structures,  # 可省略
    batches=[
        SamplingBatch(KMeansPlusPlusSampler(random_state=42), min_count=20, max_count=100, min_weight=0.6),
        SamplingBatch(DIRECTSampler(), max_count=300, min_reference_distance=0.1),
    ],
)
first, second = result.batches
```

分批开始前计算一次候选权重。达到该批 `min_count` 后，如果下一个提名点的原始权重
低于 `min_weight`，立即结束当前批，触发点留在剩余候选池。省略 `min_count` 时从第一个提名点检查，
省略 `max_count` 时可采到合格候选耗尽。最低数量仍受合格候选数量限制。

已有结构按显式 ID 或几何指纹排除。几何指纹比较原子顺序、元素、坐标、晶胞和 PBC，
坐标与晶胞保留 8 位小数。每批接受的点会成为后续批次的参考，并移出候选池。
`min_reference_distance` 可按批设置，以描述符空间中的欧氏距离过滤靠近参考集的候选，
例如在 DIRECT 聚类前使用。距离过滤只对当前批有效。

`result.batches` 按配置顺序保存 `selected_ids`、`selected_structures` 和 `stop_reason`，
权重触发时也保存 `trigger_id` 与 `trigger_weight`。`result.remaining_ids` 提供末批后的剩余候选。

## K-means++ QBC 阈值

```python
from mlip_kit.al import KMeansPlusPlusSampler

sampler = KMeansPlusPlusSampler(qbc_thresholds_mev=(3, 30))
```

阈值依次为 3 meV/atom（`energy_std_per_atom`）和 30 meV/Å（`force_std_max`）。
只有两项均低于阈值的构型才跳过。任一项达到阈值的构型仍按加权距离采样，
候选用尽或达到 `n_select` 即停止。显式指定的 `pinned` 构型优先选取并占用额度。
诊断表中的 `qbc_eligible` 标明每个候选是否达到任一阈值。

`ActiveLearningPipeline` 使用 `qbc_evaluator` 的结果。直接调用 `sampler.select()` 时，
传入 `qbc_df`，以构型 ID 为索引，两列分别使用 eV/atom 和 eV/Å。
省略 `qbc_thresholds_mev` 则按原有方式采样。

## Foundation MLIP 委员会

同一批结构依次交给 EqV2-31M-OMat、MACE-OMAT-0 Medium、eSEN-30M-OMat、SevenNet-Nano 6 Å 或 ORB-v3 conservative 20-omat。模型和权重名称见 `src/mlip_kit/al/qbc/models.json`。准备一个本机 JSON 配置，例如：

```json
{
  "weights_root": "E:/Py-Code/MLIP_model",
  "python": {
    "mace": "C:/ProgramData/anaconda3/envs/py-mace/python.exe",
    "sevennet": "C:/ProgramData/anaconda3/envs/py1/python.exe",
    "orb": "C:/ProgramData/anaconda3/envs/py1/python.exe"
  }
}
```

配置里的键 `fairchem-v1` 同时指定 EqV2 和 eSEN 的解释器。模型可用 `"models": {"orb": {"checkpoint": "D:/weights/orb.ckpt"}}` 覆盖权重路径。相对 checkpoint 路径以 `weights_root` 为准。未指定解释器时使用入口自身的 Python。两个 FairChem 权重均来自 Meta OMat24 官方仓库，需要已获授权的本地文件。

```bash
mlip-qbc doctor --config profile.json
mlip-qbc predict structures.extxyz --config profile.json --models mace,sevennet --device cpu --output predictions
mlip-qbc qbc --output predictions --models mace,sevennet --report qbc.json
```

#### Liu et al. force uncertainty

The QBC report and `CommitteeEvaluator` expose `liu_u0`, `liu_u1` and
`liu_u2` in eV/Å alongside their existing statistics.
Each Liu score finds the largest atomic force-vector deviation for each model,
then takes a weighted RMS over models.

| Score | Force center at each atom | Weights in the RMS |
| --- | --- | --- |
| `liu_u0` | Arithmetic mean | Equal |
| `liu_u1` | Arithmetic mean | Inverse force RMSE |
| `liu_u2` | Weighted mean | Inverse force RMSE |

When no RMSE is supplied, the three scores agree up to floating-point
roundoff. Pass `force_rmse` in calculator order to `CommitteeEvaluator`, or pass
`--rmse project_force_rmse.json` to `mlip-qbc qbc`. The JSON maps each selected
model ID to its positive force RMSE in eV/Å, measured on the same DFT dataset.
The batch report records the weight source and normalized per-model weights.

[Liu et al., Supplementary Table S1](https://doi.org/10.1038/s41524-025-01905-x)
is transcribed in [liu_omat24_table_s1.json](src/mlip_kit/al/qbc/liu_omat24_table_s1.json).
It contains OMat24 test-set force RMSE (eV/Å) and energy RMSE (eV/atom).
Use `--liu-omat24` to explicitly opt into the published force RMSE for matching
cached checkpoints and modalities. Energy RMSE is reference data only. For a
committee that includes GRACE-3L-OMAT-large-ft-AM, use equal weights for
`liu_u0` or provide project force RMSE for every selected model to compute a
weighted `liu_u1`. Table S1 lists GRACE-2L variants.

也可设置 `PYTHONPATH` 指向源码目录 `src`，再用 `python -m mlip_kit.al.qbc.batch` 替代命令名。每次预测按模型启动独立进程。每个结构的 JSON 保存输入序号、原子序和模型权重、能量（eV）、力（eV/Å）、ASE 应力（eV/Å³，拉伸为正，Voigt 顺序 xx、yy、zz、yz、xz、xy）和耗时。相同命令会使用已有成功记录并重试失败记录。更新 checkpoint、解释器或推理实现时使用新输出目录。GPU 使用 `--device cuda`，在 Slurm 上可沿用分配的 `CUDA_VISIBLE_DEVICES`。

QBC 读取预测缓存，支持不同的模型子集和 `--rmse`，后者是 JSON 格式的模型 ID 到正力 RMSE 的映射，建议用同一套正极 DFT 标签估计。默认等权重。输出包含力分量方差、原子力 RMS 分歧和 Liu 等的三个 (U) 指标。不同 DFT 参考的绝对能量保留在各模型的预测文件中，QBC 只计算力分歧。

#### ORB-v3 逐原子置信度

```bash
mlip-qbc predict structures.extxyz --config profile.json --models orb --orb-confidence --output predictions_orb_conf
```

默认关闭。该选项从同一次 ORB-v3 推理读取置信度，每帧 JSON 增加 `orb_confidence`。Python 调用可以传 `create_orb_calculator(..., retain_confidence=True)`，也可以将 `model_config("orb", retain_confidence=True)` 传给 `create_mlip_calculator`，在取力后从 `calc.results["confidence"]` 读取逐原子概率。此开关控制结果保留。ORB 预测的误差是单个原子三个力分量的平均绝对误差，即 `(abs(ΔFx) + abs(ΔFy) + abs(ΔFz)) / 3`。

- `atom_error_bins` 按输入原子顺序保存概率最高的误差档号（0–49）。编号越大表示预计的力分量误差越大。
- `atom_force_mae_ranges_eV_A` 和 `atom_force_mae_midpoints_eV_A` 保存每个原子最可能误差档的 `[下界, 上界]` 和中点。边界来自实际加载模型的置信度头，中点取两端的算术平均，单位均为 eV/Å。
- `max_error_bin` 和 `max_error_bin_atom_index` 记录最大档号及对应的零起始原子索引，并列时取首个。对应原子的区间及中点保存在 `max_force_mae_range_eV_A` 和 `max_force_mae_midpoint_eV_A`。

例如，50 档等分 0–0.30 eV/Å 时，档号 `1` 的范围约为 0.006–0.012 eV/Å，默认代表值为 0.009 eV/Å。中点代表概率最高的档位，不是各档按概率加权的期望值，也不是与 DFT 力比较得到的实际误差。

混合模型批次只给 ORB 写入这些字段。启用该选项时使用新的 `--output` 目录。默认 ORB 配置使用 `conservative-20-omat`。若使用 `conservative-inf-omat`，在配置的 `models.orb` 中同时指定 `model_name: orb-v3-conservative-inf-omat` 和匹配的 `checkpoint`。

#### 用 DFT 标签评估 MLIP

将 DFT 构型、总能量和原子力保存到同一份 ASE 可读文件。多帧 `extxyz` 可用 ASE 的 `energy` / `forces`，也可直接用 `mat-core` 的 `vasp_to_xyz` 导出的 `REF_energy` / `REF_forces`。用同一个文件做预测和评估：

```bash
mlip-qbc predict dft.extxyz --config profile.json --models mace,orb --output predictions
mlip-qbc evaluate dft.extxyz --models mace,orb --output predictions --report evaluation.json
```

`evaluate` 可选择单个模型或多个模型，直接读取完整的预测缓存。报告按模型汇总所有原子的三维力分量 MAE、RMSE（eV/Å），以及每帧总能误差除以原子数后等权汇总的 MAE、RMSE（eV/atom）。逐帧记录最大原子力矢量误差的模、该原子的元素和从 0 开始的索引，并保留带符号的总能与每原子能量误差（MLIP 减 DFT）。能量使用原始预测值，不做参考能对齐。

### 本地和 HPC 解释器

| 模型 | 环境依赖及迁移要点 |
|---|---|
| MACE-OMAT | `mace-torch`，现有 `py-mace` 使用旧版 e3nn。基线关闭 cuEquivariance。 |
| SevenNet-Nano | `sevenn`，要求 e3nn ≥ 0.5。Nano 单任务 checkpoint 的 modal 为 null。 |
| ORB-v3 conservative 20 | `orb-models` 0.5.5 有对应官方加载器。基线关闭 Torch Compile。 |
| EqV2、eSEN | 这两份旧 OMat checkpoint 通过官方 FairChem 1.x OCPCalculator。候选是 FairChem 1.10、Torch 2.4.1 和同一 Torch/CUDA ABI 的 PyG 扩展。组合需在目标主机验证。 |

迁移时将 `weights_root` 和解释器路径替换成目标主机现有路径。CUDA wheel 必须匹配驱动和 GPU 架构。先用 `doctor` 盘点，再用少量相同结构验收各模型的 Energy、Forces、Stress。

## 层状材料 MC

`mlip_kit.layered_mc` 提供 `LayeredOxide_MCOrderingClass`、Na/Vac 精确占位快照以及独立 TM 排序的 plan、prepare、run 接口。安装可选依赖 `layered-mc`，按模型选择 MACE 或 CHGNet。自动枚举超胞还需要 icet，也可显式提供矩阵。

通用 `MCGenerator`、层状搜索、独立排序共用 Metropolis 接受函数，交换能差均以整个超胞的 eV 计。层状 Na 和 TM 交换要求新旧结构原子数相同，将主模型每原子能差乘以实际原子数（含所有元素，不计空位）。排序、早停阈值 `energy_tol` 和原有结构检查仍用 eV/atom。

层状搜索在 `settings.json` 记录 `accept_energy=main_model_energy_total`，正常交换的轨迹同时报告 `delta_E_main_model_total`（eV）和 `delta_E_main_model_per_atom`（eV/atom）。旧版 `main_model_energy_per_atom` 的接受概率与新版不同。比较搜索效果时保留各自的版本与随机种子，勿混接新旧链。去重、弛豫和提前停止使这些搜索轨迹不能直接用作平衡系综样本。项目负责历史范围、持久化和调度。

独立排序要求 H 的前两行第三列为零，且第三行第三列为正。没有合格候选时返回 `no_valid_candidates`。若导出中断，用同一计划与模型重新调用 `run_ordering_search` 可恢复导出。仍在运行或状态不明的占位需先核实并按原流程处理。

## 固定 TM 的 Na 正则采样与副本交换

`mlip_kit.layered_mc.equilibrium` 每个实例固定一个 TM 排布、堆垛、滑移方向和 Na 数。每个温度槽每步做一次提议。下例手工给定三个占位的整胞能量，单位 eV。

~~~python
from mlip_kit.layered_mc.equilibrium import NaSampler
energies={(0,):0.,(1,):.02,(2,):.04}
mc=NaSampler(3,(0,),[300,600,1200],energies.__getitem__,seed=42,exchange_every=5)
for rows in mc.run(5000):
    cold=rows[0]
assert cold.step==5000 and mc.evaluations==3
~~~

接入 ASE 时，调用者提供去掉 Na 的周期 `host`、完整分数位点表 `scaled_sites`、已加载的单个 `calculator`、已占位编号 `initial` 及以下回调。每个工作进程在循环外加载一次计算器。所有温度轮流调用它。

~~~python
from mlip_kit.layered_mc.equilibrium import NaSampler, RelaxedNaModel
model=RelaxedNaModel(host,scaled_sites,calculator,matches=matches,fmax=0.1,relax_cell=True)
mc=NaSampler(model.n_sites,initial,[300,600,1200],model,allowed=allowed,
             seed=21,exchange_every=10,max_evaluations=3000)
for rows in mc.run(5000):
    record(rows)
~~~

- `allowed(occupation)` 只检查静态占位约束，如模板中的互斥。非法提议保留原状态。默认 95% 在已占和未占位置各均匀取一个交换，5% 从全部等 Na 数子集均匀重排，后者可连接局部交换不连通的分支。全局提议概率可设为 0，但须单独检查遍历性。没有显式迁移时间或滑移势垒。
- `matches(atoms, occupation)` 必须核实相、方向及 TM 骨架未改变。弛豫采用 LBFGS，默认变胞。输出原子按原宿主顺序后接位点编号递增的 Na。另检查各 Na 最近模板位点唯一且对应原位点，默认最大偏移 0.75 Å。需按体系验证投影和宿主整体平移影响。未收敛或非有限能量抛出异常并停止。可重复判定的排除态才返回 None。
- 相同实例内，按排序后的完整 Na 占位缓存整胞能量或排除标记。初始结构、模型和回调不得在运行中改变。缓存仅在内存中，跨温度共用。可反复 `run(n)` 延续链，预算耗尽或出错停止。评估预算含初态，按整轮检查，不能使用首次未完成的半轮。另建实例用于独立随机种子及不同材料。
- 标准弛豫从统一骨架开始。要检验路径依赖，可比较 `model.relax(target)` 与 `model.relax(target, parent=previous)` 的 valid、energy 和 steps。previous 必须是同一模型下调用者保留的已接受末态。后者继承晶胞、宿主和未动离子，新位点按继承晶胞映射。继承结果只用于对照，不写入平衡能量缓存。
- `record` 由调用者提供，含拒绝和重复访问。每行的 `proposed, move, cached` 是本温度交换前的局部提议信息，`occupation, energy, walker` 是温度交换后的当前状态。相邻温度交替奇偶配对，设 `exchange_every=0` 可关。交换不调用计算器。固定温度统计按 slot，往返检查按 walker。
- 先移除热化段，再用 `diagnose(chains, block=50)` 逐个分析能量、O/P 层 Na 数等关键观测量。行是同一温度的独立梯组，列是等间隔采样步。输出批均值近似 ESS、MCSE 和秩归一分裂及折叠 R-hat。每条链至少四个完整块，尾部不足一个块的部分舍去。应检查不同块长，常数序列无法证明混合。用 `PrecisionStop({"E": 0.0002, "O": 0.05})` 及 `rule.check(step, {"E": d_e, "O": d_o})` 可按多个观测量连续检查。此例 E 输入须预先转为 eV/TM，O 为 O 层 Na 数。规则默认各项 ESS ≥ 400、R-hat < 1.01 且连续三次满足精度，须由调用者在分段运行间显式启用。达步数或预算上限均不表示收敛。
- `integrate(temperatures, mean_energies, log_states=...)` 接受升温有序的温度槽及匹配的平均整胞 eV，末槽必须是 `math.inf`，对应 β=0 的合法状态均匀参考。给定**同一支持集**的精确 ln Ω，梯形积分输出有限温度槽的构型 F（eV/胞）。如果额外的相或位点检查排除了部分合法模板，不能照用原模板计数。没有可靠计数时仅报告采样统计。需要另验积分网格、采样误差和尺寸效应。未计同一占位的多畸变分支、振动或磁熵。
