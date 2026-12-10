> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 合成氨一段转化炉管壁温梯度累积与数值对齐 (`reformer_tube_acc`)

面向合成氨一段转化炉辐射段多排炉管红外测温与水碳比实时监测的纯 Python 3.11 标准库服务。系统支持多管排批处理、红外测温仪异常哨兵屏蔽、补齐槽位零贡献掩码、跨管排确定性归约、分段平滑超温蠕变寿命衰减梯度更新、热点跳车隔离与长尾高负荷样本保留，以及基于 SQLite WAL 的炉温边界版本账本与回滚冻结。

## 运行环境

- Python 3.11+（零第三方依赖，仅使用标准库）
- Docker / Docker Compose（兼容 `linux/arm64` 与 `linux/amd64`）

## 目录结构

- `src/reformer_tube_acc/furnace_row_in/`: 多排炉管壁温与水碳比批接入、时间窗校验与微批切片
- `src/reformer_tube_acc/pyro_sentinel_mask/`: 测温哨兵值过滤、补齐槽位零掩码与锚点平移特征缩放
- `src/reformer_tube_acc/tube_pair_reduce/`: 跨炉管排与分片的规范键确定性树形归约
- `src/reformer_tube_acc/creep_weight_sched/`: 分段平滑 L1 蠕变寿命衰减梯度累积与版本化学习率调度
- `src/reformer_tube_acc/hotspot_trip_gate/`: 炉管热点离群隔离、长尾高负荷保权与对拍准入检查
- `src/reformer_tube_acc/reformer_snap_wal/`: SQLite WAL 炉温边界版本账本、检查点快照、幂等提交与回滚冻结
- `src/reformer_tube_acc/tube_audit_sync/`: 批前/批后数值对账摘要与审计流水同步
- `src/reformer_tube_acc/furnace_bench_probe/`: 全链路串联、五态对拍验证、故障回放及线性复杂度压测
- `src/reformer_tube_acc/furnace_resume/`: 红外断线后管排样本分轮续传、管位清单收齐判定、乱序拆包/重试/空管位/超窗补包去重与挂起、收齐后沿用批次入口只结清一次、整炉跳闸按收齐状态刷新，以及千管续传耗时/内存压测；同名能力另以兼容包 `furnace_resume_sync/`、`tube_round_resume/` 暴露
- `src/reformer_tube_acc/cli.py`: 命令行入口
- `src/reformer_tube_acc/http_api.py`: 标准库 `ThreadingHTTPServer` HTTP 服务

## 快速命令

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 跑通端到端示例与回滚冻结演练
PYTHONPATH=src python3 -m reformer_tube_acc.cli demo

# 线性吞吐与 tracemalloc 内存压测
PYTHONPATH=src python3 -m reformer_tube_acc.cli bench --items 1500 --batch-size 50

# 多场景故障回放与五态批不变验证
PYTHONPATH=src python3 -m reformer_tube_acc.cli fault-replay

# 续传专项：分轮补齐/挂起/只结清一次/重试去重/跳闸刷新全场景回放
PYTHONPATH=src python3 -m reformer_tube_acc.cli resume-replay

# 千管续传线性耗时与 tracemalloc 内存上限压测
PYTHONPATH=src python3 -m reformer_tube_acc.cli resume-bench --items 1000

# 启动 HTTP 服务（默认端口 8000，容器映射 18402:8000）
PYTHONPATH=src python3 -m reformer_tube_acc.cli serve --host 0.0.0.0 --port 8000
```

## 管排分轮续传与一次性结清 (`furnace_resume`)

红外断线后，一个炉次扫描网格（`bank_id + row_code + tube_no + scan_seq` 的管位清单）
的样本会按运输轮次拆包续传。`FurnaceResumeCoordinator` 沿用既有批次入口
`FurnaceBenchProbeService.submit_and_commit_batch` 完成 Mask→归约→蠕变更新→跳闸门→
WAL 提交→审计的全链路，自身只负责会话状态与结清时机：

1. **建会话与清单**：`POST /api/v1/reformer/resume/sessions` 携带 `resume_id`、时间窗与
   `expected_rows`（`{bank_id,row_code,tube_count|tube_nos,scan_seq}`）或 `expected_positions`。
2. **分轮续包**：`POST /api/v1/reformer/resume/sessions/{id}/packets`（或直接向
   `POST /api/v1/reformer/batches` 追加 `resume_id` 字段，`batch_id` 即包幂等键）。
   - 未收齐的管排保持 `pending` 挂起：不提交检查点、不发布权威跳闸，`/state` 修订号不变。
   - 包级 `packet_id` + 样本载荷摘要幂等；管位级 `(bank,row,tube_no,scan_seq)` 去重，
     同包重试（含换 `packet_id` 重包）只吸收为重复计数，绝不重复计样或翻倍。
   - 乱序拆包经规范键排序归并；`slot_padded=true` 空管位零贡献且计入覆盖；
     超窗（含宽限）补包计入 `future/expired_rejected`，不进入结清数据集。
3. **系统决定结清发布**：默认 `auto_settle=true` 且 `required_coverage_ratio=1.0`，
   最后一个期望管位到齐即自动结清；也可 `auto_settle=false` 后显式
   `POST .../settle`。交班时限可 `{"force": true}` 强制部分结清，报告与状态标记
   `forced/forced_settled` 及实际 `coverage_ratio`。
4. **只结清一次**：结清以 `resume_id` 作为 WAL `batch_id` 走原有乐观锁与载荷幂等；
   重复 settle/重放返回 `already_settled`，修订号只 +1，对账审计只写一条。
5. **跳闸按整炉刷新**：结清用去重后的完整整炉数据集重新执行门控，
   `overtemp_trip_active` 与权重/寿命步长等价于对规范完整集的一次普通批次提交
   （回放中最大权重偏差为 `0.0`）；挂起期可用 `GET .../preview` 查看只读的半炉
   临时提示，它不落账本、不覆盖已发布跳闸。

终端自检：`make resume-replay`（5 类对抗场景全过）与 `make resume-bench`（千管
O(N) 耗时/内存比率与绝对上限）。
