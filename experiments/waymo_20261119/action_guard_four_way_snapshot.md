# 几何 FSM–HOCBF-QP 动作校验版：四组对比快照

同一 TD3 检查点、同一批 100 个 Waymo 原生验证场景、相同的 MetaDrive 设置。CPU 确定性评估，每回合最多 100 步，`crash_vehicle_done=False`。场景未按路线长度或模型结果筛选，但这批场景已用于版本分析，不是新版本的独立复测集。

完整版使用[几何选边和动作校验配置](../../cfgs/rta_fsm_hocbf_geometric_guard.json)。关闭后向保护组仍使用同一配置与动作校验，只关闭对应的后向触发和屏障机制；RSS 为项目内 MetaDrive 适配版，不代表对原 RSS 方法的完整复现。[严格优先配置](../../cfgs/rta_fsm_hocbf_geometric_priority.json)是另一种可选方案，不是本表使用的完整版。默认配置不变。

| 指标 | 无 RTA | RSS 适配 | 关闭后向保护 | 完整版 |
| --- | ---: | ---: | ---: | ---: |
| 自车被追尾率 | 6% | 42% | 7% | 2% |
| 发生前向或侧向首次接触的场景数 | 11 | 5 | 2 | 0 |
| 总碰撞率 | 14% | 45% | 8% | 2% |
| 越界率 | 35% | 21% | 20% | 19% |
| 到达率 | 71% | 25% | 76% | 80% |
| 无碰撞、无越界到达率 | 57% | 24% | 67% | 74% |
| 平均路线完成度 | 60.49% | 27.64% | 65.06% | 65.73% |
| 平均回合奖励 | 31.98 | −2.74 | 41.59 | 43.24 |
| 全控制步平均速度 | 9.87 m/s | 2.86 m/s | 9.58 m/s | 9.85 m/s |

碰撞与追尾按整回合统计，同类事件一场只计一次。前向或侧向首次接触按各对手车辆首次接触时相对自车的位置分类，不用于判断责任；表中事件并非互斥。相比无 RTA，完整版有 5 场原追尾未再次发生、1 场保留、1 场新增。完整版的两场追尾分别为场景 47、49（索引从 0 开始）。同一批场景上的旧版 FSM 为 1 场被追尾，不应把本结果解读为优于旧版的追尾率。

完整版 4,464 个控制步中，动作校验直接通过 3,349 步、修正 644 步、优先组不可行 471 步。优先组有解时，不为满足纯后向约束而放松道路及已激活的非后向约束；优先组不可行时保留有界应急动作。这是模型内的优先级，不是实际无碰撞保证。四组任务并行运行，不用本报告比较运行延迟。

## 归档与复跑

- [完整汇总及逐场配对报告](../../analysis_outputs/waymo_action_guard_four_way_100.json)，SHA-256：`42c087d18d2ea15b9a30a5ebd82cd057f18b426c187eea41f3931e3b977929fc`。
- 原始分组报告：[无 RTA](../../analysis_outputs/waymo_guard_four_way_none_run01.json)、[RSS 适配](../../analysis_outputs/waymo_guard_four_way_rss_rta_run01.json)、[关闭后向保护](../../analysis_outputs/waymo_guard_four_way_fsm_hocbf_qp_no_rear_run01.json)、[完整版](../../analysis_outputs/waymo_guard_four_way_fsm_hocbf_qp_run01.json)。各组哈希见汇总报告的 `worker_source`。
- [冻结评估输入报告](native_unfiltered_no_rta.json)和[场景清单](native_unfiltered_manifest.json)用于核对场景、模型和环境。TD3 权重及 Waymo 原始数据不随提交附带，复跑需要还原冻结报告中引用的本地输入。源码文件哈希对应评估时的工作区字节，检出时的换行符转换可能改变文件哈希。

在仓库根目录运行同一评估程序（串行执行，输出到新文件）：

```powershell
conda activate adv-bmt
python -u scripts/compare_waymo_rta.py `
  --baseline experiments/waymo_20261119/native_unfiltered_no_rta.json `
  --full-config cfgs/rta_fsm_hocbf_geometric_guard.json `
  --output analysis_outputs/waymo_action_guard_four_way_replay01.json
```
