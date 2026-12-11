# 后向几何选边：100 场配对实验快照

本次只对比原版 FSM 与几何选边 FSM。两组在完全相同的 TD3 检查点、100 个未按结果换场的 Waymo 原生场景和 MetaDrive 设置下确定性评估（CPU、每回合最多 100 步、`crash_vehicle_done=False`）。新旧配置仅差 `fsm_geometric_rear_escape`；FSM 状态转换和下层 HOCBF-QP 未改动。本次未实现前向/侧向优先于后向的约束回退。

## 汇总结果

| 指标 | 原版 FSM | 几何选边 FSM |
| --- | ---: | ---: |
| 自车被追尾率（整回合物理接触审计） | 1%（1/100） | 2%（2/100） |
| 总碰撞率（整回合） | 1% | 2% |
| 越界率 | 18% | 19% |
| 到达率 | 80% | 80% |
| 无碰撞、无越界到达率 | 74% | 74% |
| 平均路线完成度 | 65.82% | 65.32% |
| 平均回合奖励 | 43.08 | 42.84 |
| 全控制步平均速度 | 9.81 m/s | 9.74 m/s |

几何选边没有减少任何一场追尾；新增第 47 场（`470b118a975f7398`，后车 185，第 88 步），第 49 场（`c37fa6a0a21345f3`）两版均在第 46 步被追尾。序号与报告的 `scenario_index` 一致（从 0 起）。这一批场景不支持新版在防追尾上优于原版，默认仍使用原版。

## 第 47 场回放诊断

第 55 步首次分歧。右侧可用净宽约 2.01 m，由参考路线边界限制；按当前投影和安全余量，完全错开需 2.12 m，新判据因此不发起横向避让。第 66 步新版执行的归一化转向为 −0.88，原版为 −0.15；第 68 步新版左后角的道路安全裕度约为 −4.9 mm，触发道路恢复。这是低于模型安全裕度，不是实际越界。

单场诊断中，停用道路恢复分支但保留道路约束使首次追尾提前至第 82 步；仅换第 66 步的转向仍在第 91 步被追尾；保留新版选边和纵向参考，仅在第 55–79 步采用旧版右避让的曲率参考，再由同一个 QP 求解，100 步内未碰撞、未越界。这些是结果出来后的诊断回放，不计入上表，也不支持把同样的时间窗口或转向硬编码进控制器。

## 归档与复跑

- [完整逐场配对报告](../../analysis_outputs/waymo_geometric_rear_compare.json)（包含指标、配对场景 ID、逐步物理接触审计和评估源码哈希）。SHA-256：`ee5725f74a73911a2d89e8d3f7638e2ef06acd629f67d45bdb169475c3787e39`。
- [冻结的无 RTA 输入报告](native_unfiltered_no_rta.json)（用于锁定模型和场景清单，不是本次两组对比的第三组结果）。
- [原版配置](../../cfgs/rta_fsm_hocbf_default.json) · [几何选边配置](../../cfgs/rta_fsm_hocbf_geometric.json)。模型和 Waymo 数据不纳入本次提交；复跑依赖冻结报告中记录的本地输入路径及其哈希。

从仓库根目录运行，输出到新文件以保留本次快照：

```powershell
conda activate adv-bmt
python -u scripts/compare_waymo_rta.py `
  --baseline experiments/waymo_20261119/native_unfiltered_no_rta.json `
  --geometric-config cfgs/rta_fsm_hocbf_geometric.json `
  --output analysis_outputs/waymo_geometric_rear_compare_replay01.json
```
