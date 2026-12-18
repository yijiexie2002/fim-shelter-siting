# 基于 FIM 的新增避难所选址

给定常开的原有避难所、候选场所、容量、楼栋需求和路网距离，寻找使**每个指定随机种子下全部需求均获安置**的最少新增场所，并返回该数量下的全部可行组合。默认累计步行上限为 2,500 米，包括满员后的改选路程。

**English abstract.** This reference implementation finds every minimum-cardinality shelter expansion that accommodates the entire fixed demand for each prescribed simulation seed. Necessary coverage and maximum-flow tests prune infeasible layouts. A static preference model only orders the survivors. A layout-specific flood-induced mobility (FIM) simulation and time-ordered admission process verify each survivor, including cumulative walking distance after rejection. The distribution contains synthetic inputs only. The default NumPy backend and optional C++17 movement kernel share the same random stream, admission rules and search logic.

## 运行示例

在包含本文件的目录中执行。使用 Python 3.10 或更高版本，默认仅依赖 NumPy。建议使用独立虚拟环境。

```bash
python -m pip install -r requirements.txt
python -m fim_siting --demo 6 --max-add 4 --output screened.json
python -m fim_siting --demo 6 --max-add 4 --mode exhaustive --output full.json
python -m fim_siting --demo 65 --max-add 4 --mode screened --output fast65.json
python -m fim_siting --demo 65 --max-add 4 --mode enum-coverage --output enum65.json
python -m fim_siting --demo 65 --max-add 4 --mode coverage
python -m unittest discover -s tests -v
```

示例由 [demo.py](fim_siting/demo.py) 生成。虚构街道上的 8 个起点各有 25 人，2 处原有场所常开。两处拥挤地区各有一组居民只能到原有场所。若可改选的人先占满原有席位，部分居民即使在统一分配下可获安置，也会在自主选择下落空。

| 合成算例 | 检查范围 | 完整模拟次数 | 预期结果 |
|---|---|---:|---|
| 6 处候选，分层求解 | 0 至 4 处，4 组通过必要条件 | 20 | 唯一最少解为 B1、B2、B4、B6 |
| 6 处候选，直接穷举 | 0 至 4 处，逐一模拟 57 组 | 285 | 同一最少解，5 次均安置 200 人 |
| 65 处候选，分层求解 | 下界层生成 4 组可覆盖组合 | 20 | 同一最少解 |
| 65 处候选，逐组覆盖后模拟 | 枚举 722,866 组，覆盖通过 4 组 | 20 | 首次命中第 45,890 组，继续核验后确认最少解唯一 |
| 65 处候选，覆盖审计 | 逐一核对 722,866 组 | 0 | 其中 4 处层共 677,040 组，4 组覆盖全部起点 |

65 处示例在已服务地区增加了 59 个备选位置，用来检查组合计数。上述结果仅描述合成算例，不包含任何城市实测记录。

## 可选 C++17 加速

默认使用 `--backend numpy`，无需编译。macOS 或 Linux 上可用支持 C++17 的 Clang 或 GCC 编译[网格移动内核](fim_siting/terminal.cpp)。下面的第一条命令在本地显式构建，其余命令不会自动编译或下载文件。

```bash
python -m fim_siting.native --build
python -m fim_siting --demo 65 --max-add 4 --mode screened --backend cpp
python -m fim_siting --demo 65 --max-add 4 --mode enum-coverage --backend cpp
python -m unittest discover -s tests -v
```

默认编译器为 `c++`，可将环境变量 `CXX` 设为编译器程序路径。动态库仅生成在本地 `fim_siting/_build/`，源码更新后需要重新构建。未构建时测试会跳过可选后端的 4 项核验。

C++ 内核只计算终止流。网格尺寸取自输入，开放场所评分、随机序列、偏好映射、动态安置及求解逻辑与 NumPy 版共用。若多个目标的评分和距离均并列，当前终止流调用从同一种子以 NumPy 重新计算，次数记为 `numpy_fallbacks`。完整测试在合成算例上逐条比较两个后端、两种搜索方式所得的 20 条模拟记录。

同机对照应固定计算后端、线程数、输入和种子，在同一进程中预热后交替运行两种搜索方式，分别记录各轮 `elapsed_s`。下例在合成数据上核对解及逐次结果，并汇总六轮时间。运行前先完成构建。若改用默认后端，将 `backend` 改为 `"numpy"`。合成数据计时仅用于检查运行过程，不能推算其他地区的性能。

```python
from statistics import mean
from fim_siting import solve
from fim_siting.demo import synthetic

case, backend = synthetic(65), "cpp"
modes = ("enum-coverage", "screened")
times = {mode: [] for mode in modes}
solve(case, max_add=4, backend=backend)
reference = None
for i in range(6):
    for mode in (modes if i % 2 == 0 else modes[::-1]):
        result = solve(case, max_add=4, mode=mode, backend=backend)
        rows = {tuple(x["added"]): x["runs"] for x in result["evaluated"]}
        if reference is None:
            reference = (result["solutions"], rows)
        assert (result["solutions"], rows) == reference
        times[mode].append(result["elapsed_s"])
print({mode: mean(values) for mode, values in times.items()})
```

## 方法与最少性依据

1. **覆盖下界**。对没有可达原有场所的正需求起点，收集在距离上限内且容量为正的候选集合。每个集合至少要选一处。若其中有互不相交的 *q* 个集合，至少要新增 *q* 处。下界层从这些集合中各选一个，再核对全部约束。集合重叠时仍检查其他约束，高于下界的层按组合枚举。
2. **容量上限**。以起点需求和场所容量为边容量，在二分网络上求整数最大流。任何实际接收均满足起点到最终场所的可达条件和容量限制，因而接收人数不会超过此上界。若上界小于需求总量，直接排除该组合。相同可达集合的起点只在最大流计算中合并。
3. **行为排序**。只开放原有场所，按设计种子分别计算终止流并求均值。将终止流映射为各方案的场所偏好，静态分摊席位，最多迭代 8 轮。估计接收人数仅决定求值次序，低分组合仍完整模拟。
4. **动态核验**。对每个保留组合、每个种子重新计算网格流向、楼栋偏好与实际接收。所有种子均满足全员安置才判为可行。首次出现可行解后，仍完成该层所有组合的核验。因此返回全部最少解，不要求多开场所一定改善模拟结果。

### 四种对照方式

| 模式 | 逐组合检查内容 | 搜索终点 |
|---|---|---|
| `screened` | 覆盖下界、最大流、偏好排序、完整模拟 | 完成首个可行层 |
| `enum-coverage` | 按输入列序枚举，逐栋检查全部正需求的覆盖，覆盖通过即完整模拟。无分组、最大流和偏好排序 | 从零新增到指定上限，首次命中后继续 |
| `exhaustive` | 每组均完整模拟，包括未覆盖和容量不足的组合 | 完成首个可行层 |
| `coverage` | 独立构造二进制掩码，穷举核对覆盖，不执行安置模拟 | 从零新增到指定上限 |

两种动态枚举模式的 `first_hit.ordinal` 和 `first_hit.level_ordinal` 分别为首次达标的累计序号和层内序号，均从 1 起计，包含被排除的组合。`first_hit.elapsed_s` 为首次达标时的累计用时。首次达标后，只有核验完同一新增数量下的其他组合，才能判断最少解是否唯一。

### FIM 与安置规则

- 以全域背景人口推算流向。网格人口按最多 100 人分为计算单元，感知半径为 1 格或 2 格，概率分别为 0.4 和 0.6。危险格和无人居住格产生排斥。吸引评分采用安全屋顶面积乘以 `1 + 0.1 × 格内开放场所数`。从众项取邻域格内平均运动方向的单位向量之和。
- 每轮冻结目标选择时的占用量，按随机顺序沿允许的八邻域移动，每格承载上限取初始网格人口最大值。抵达局部目标或访问同一格超过 3 次时停止。600 轮内未收敛会抛出异常。网格承载量与场所接收容量独立。
- 按起点所属格的终止人口比例形成偏好。每个终止格映射到该起点可达、仍有初始容量且距离终止格最近的开放场所。缺少终止流时使用起点格，终止格到所有可选场所均无通路时回退至起点最近场所。距离并列按输入列序处理。
- 实际需求逐起点按最多 50 人分组，在前 4 个时间步释放，每步步行 250 米，每段至少 1 步。先接收当步到达者，再让新出发和被拒者选择。居民看到当前空位，途中不预留席位。同一步到达的先后次序由种子与人员编号确定。允许部分接收，剩余人员改选。
- 每次改选均需满足起点直达限制、剩余累计路程预算和当前可用席位，并排除已尝试场所。按可用场所的偏好权重抽取，无正权重时选当前位置最近的可用场所。无处可选计为未安置。程序核对人员编号无重复和遗漏、人数守恒、席位上限、累计距离。

## 替换数据

```bash
python -m fim_siting --demo 6 --max-add 4 --save-demo example.npz
python -m fim_siting --input example.npz --max-add 4 --limit-m 2500 --seeds 501 502 503 504 505
```

使用 `numpy.savez_compressed` 构建同名数组，或直接创建 [Case](fim_siting/case.py) 后调用 `case.save("case.npz")`。文件不使用 pickle。设 *n* 为起点数，*m* 为场所数，网格为 *h × w*，*g = h × w*。格号从 0 起，按行优先展开。距离单位为米，断路用正无穷 `np.inf`，禁止负值或 NaN。

| 数组 | 形状 | 含义 |
|---|---|---|
| `labels` | m | 唯一的 Unicode 场所编号 |
| `existing` | m | 布尔值，真为常开，假为候选 |
| `capacity` | m | 固定接收人数，非负整数 |
| `demand` | n | 固定起点需求人数，非负整数 |
| `od` | n × m | 起点至场所的步行路网距离 |
| `between` | m × m | 改选时从行场所到列场所的距离 |
| `origin_cell`、`site_cell` | n、m | 起点和场所所在的格号 |
| `terminal_m` | g × m | 终止格至场所的步行距离 |
| `population`、`roof` | h × w | 网格背景人口及安全屋顶面积，非负有限数 |
| `domain`、`unknown` | h × w | 模拟范围及资料缺失标记 |
| `uninhabited`、`hazard` | h × w | 无人居住及危险标记 |
| `transitions` | h × w × 8 | 有向通行标记，按东、东南、南、西南、西、西北、北、东北排列 |

输入前自行确定固定研究范围与需求分母。程序保留所有输入起点，包括没有通路的起点。背景人口只计算方向，安置率分母为 `demand.sum()`。更换区域时一起更新距离、网格映射、通行条件与容量，保留各数组的行列对应关系。

## 阅读结果

- `minimum_additions` 为最少新增数，`solutions` 仅列出新增场所。`[[]]` 表示常开场所已满足目标。`optimal` 表示已找到全部最少解，`no_solution_through_limit` 表示在指定搜索范围内未找到，`infeasible` 表示全域已排除或有起点无可达场所。
- `levels` 分层记录覆盖排除、容量排除及完整模拟的组合数。`ranking_flows` 统计排序用的常开基线终止流次数，单独于完整模拟次数 `simulations`。使用 `--output` 可保存各方案、各种子的安置、未安置、拒收人次、步行距离和出发、偏好、分配矩阵的 SHA-256 摘要。拒收人次可能重复计人。
- `elapsed_s` 为本机求解墙钟时间，包括排序基线，排除输入加载、文件导出。计时比较应使用同一机器、相同候选域及种子，预热后交替重复测量。逐组覆盖检查耗时和直接穷举完整模拟耗时需分别记录。首次命中不能证明唯一性。
- 默认采用种子 501 至 505。结论限定在给定数据、容量、距离上限、行为参数和种子集合。实地应用前仍需独立种子检验及本地校准。网格终止流使用稠密 *g × g* 数组，大网格和大规模无剪枝穷举需评估内存与计算成本。

## 研究依据

移动机制参考 Tang J., Lyu W., Zhao P. 等的 [Human mobility dynamics for cost-effective flood emergency resource allocation](https://doi.org/10.1038/s41893-026-01886-9)，*Nature Sustainability* **9**, 1569–1581 (2026)。原研究资料见 [PKU-FIM](https://github.com/WeiLyu59/PKU-FIM)。

本目录为本课题的独立 Python 和 C++ 实现，按上述规则重建移动机制，并加入场所映射、动态安置和新增选址求解。未打包上游源码、私有地理数据或原始人员记录。
