# 数据契约与接口规范 (`reformer_tube_acc`)

## 1. 核心数据契约

### 1.1 炉管红外采样记录 (`TubeSkinSample`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `bank_id` | `str` | 转化炉管排/燃烧区编号（如 `BANK-N1`） |
| `row_code` | `str` | 炉管排代码（如 `ROW-A`） |
| `tube_no` | `int` | 排内炉管序号 |
| `scan_seq` | `int` | 红外扫描轮次序号 |
| `ts_ms` | `int` | 采样毫秒时间戳 |
| `skin_temp_c` | `float` | 炉管外壁红外温度（°C） |
| `steam_carbon_ratio` | `float` | 工艺气水碳摩尔比（S/C） |
| `flue_gas_temp_c` | `float` | 辐射段烟气温度（°C） |
| `tube_pressure_mpa` | `float` | 管内介质压力（MPa） |
| `burner_firing_pct` | `float` | 对应烧嘴负荷百分比（%） |
| `creep_damage_rate` | `float` | 观测蠕变损伤衰减目标值 |
| `slot_padded` | `bool` | 管位对齐补齐标志（为 `true` 时零贡献） |

### 1.2 温度边界策略与检查点 (`BoundaryPolicy` / `CheckpointSnapshot`)

- `policy_version`: 边界策略版本号（如 `reformer-boundary-v1`）
- `policy_digest`: 策略参数 SHA-256 摘要，校验跨模块状态一致
- `revision`: 全局递增乐观锁修订号（初始为 `1`）
- `weights`: 5 维蠕变寿命衰减权重向量
- `bias`: 偏置项
- `grad_accum`: 5 维版本绑定梯度累积缓冲
- `step`: 有效权重更新总步数

## 2. 数值与时间窗规则

1. **时间窗准入**：仅接受满足 `window_start_ms - late_grace_ms <= ts_ms <= window_end_ms` 的样本；未来时间戳与过期迟到样本均记录拦截计数。
2. **哨兵与补齐隔离**：`slot_padded=true`、命中测温哨兵列表（默认 `-999.0`、`-9999.0`、`9999.0`）或非有限数值的记录在掩码阶段权重置零，不计入均值、方差及有效梯度步数；全补齐微批不推进模型步数。
3. **五态批不变性**：同一批次在逐条、微批、整批、乱序与跨管排分片五种模式下，更新后权重最大绝对偏差不超过 `max_parity_delta`（默认 `1e-9`）。
4. **离群与长尾保权**：标准化残差或温度偏离度处于 `[long_tail_z, trip_z]` 区间的高负荷样本保留并按平滑比例降权；超过 `trip_z` 的畸变样本隔离至 `quarantined_tubes`。
5. **超温跳闸判据**：当有效炉管最高壁温达到 `temp_alarm_c` 或隔离比例异常升高时，输出 `overtemp_trip_active=true`。
6. **分轮续传与一次性结清**：续传会话以 `resume_id` 标识，携带管位清单 `expected_rows`/`expected_positions`；未收齐管排状态为 `pending` 并挂起，期间不得推进修订号或发布权威跳闸。续包按 `packet_id`+载荷摘要做包幂等，并按管位身份 `(bank_id, row_code, tube_no, scan_seq)` 对样本去重；乱序拆包经规范键归并，`slot_padded` 空管位零贡献，超窗补包计入拦截且不进入结清集。收齐后以 `resume_id` 为批次号沿 `/batches` 同一入口结清恰好一次（重复结清返回 `already_settled`，修订号只递增一次），整炉寿命权重/步长与跳闸必须等于规范完整集的一次普通批处理结果。`force=true` 仅用于交班时限的显式部分结清，须标记 `forced` 与 `coverage_ratio`。

## 3. HTTP API 接口

- `GET /healthz` -> `200` 服务探活与当前修订号
- `GET /routes` -> `200` 全部已注册路由列表
- `GET /api/v1/reformer/state` -> `200` 当前边界策略、修订号、权重、跳闸状态与冻结批次数
- `POST /api/v1/reformer/batches` -> 提交炉管采样批（含 `batch_id`、`expected_revision`、`policy_version`、`window_start_ms`、`window_end_ms`、`samples`）；正常提交或同载荷幂等重放返回 `200`，修订号冲突/版本不匹配/异载荷冲突/冻结批次返回 `409`，格式错误返回 `400`
- `POST /api/v1/reformer/policies/rollback` -> 按 `target_revision` 回滚或按 `retract_batch_id` 撤回；成功返回 `200`，版本冲突返回 `409`，目标不存在返回 `404`
- `GET /api/v1/reformer/audit` -> `200` 返回近期对账与回滚冻结审计日志
- `GET /api/v1/reformer/resume` -> `200` 返回全部续传会话摘要列表
- `POST /api/v1/reformer/resume/sessions` -> 创建续传会话（`resume_id`、`window_start_ms`、`window_end_ms`、`expected_rows`/`expected_positions`、结算策略）；重复创建同 id 返回既有快照 `200`，格式错误 `400`
- `GET /api/v1/reformer/resume/sessions/{resume_id}` -> `200` 返回收齐进度、缺失管排、去重/拦截计数与结清报告；未知会话 `404`
- `GET /api/v1/reformer/resume/sessions/{resume_id}/preview` -> `200` 返回当前半炉数据的只读临时跳闸/寿命视图（不落账本）
- `POST /api/v1/reformer/resume/sessions/{resume_id}/packets` -> 提交一个续传包（`packet_id`、`samples`、`round_seq` 等）；相同 `packet_id`+相同载荷重放返回 `packet_replayed=true`；同 id 异载荷 `409`；已结清会话收到新包 `409`
- `POST /api/v1/reformer/resume/sessions/{resume_id}/settle` -> 系统结清发布；未收齐且未 `force` 返回 `409 resume_not_complete`（附缺失管排与覆盖率）；收齐后返回 `200 ResumeSettlementReport`，重复调用返回 `already_settled=true`
- `POST /api/v1/reformer/resume/packets` -> 与上同，但 `resume_id` 放在请求体
- `POST /api/v1/reformer/batches` 的续传扩展：请求体携带 `resume_id`（`session_id` 同义）时，`batch_id` 用作续包幂等键，按续传语义处理；可选 `settle=true` 在入包后触发结清
