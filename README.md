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

# 启动 HTTP 服务（默认端口 8000，容器映射 18402:8000）
PYTHONPATH=src python3 -m reformer_tube_acc.cli serve --host 0.0.0.0 --port 8000
```
