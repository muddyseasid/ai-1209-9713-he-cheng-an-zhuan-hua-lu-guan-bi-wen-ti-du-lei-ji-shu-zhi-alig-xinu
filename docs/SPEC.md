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

## 3. HTTP API 接口

- `GET /healthz` -> `200` 服务探活与当前修订号
- `GET /routes` -> `200` 全部已注册路由列表
- `GET /api/v1/reformer/state` -> `200` 当前边界策略、修订号、权重、跳闸状态与冻结批次数
- `POST /api/v1/reformer/batches` -> 提交炉管采样批（含 `batch_id`、`expected_revision`、`policy_version`、`window_start_ms`、`window_end_ms`、`samples`）；正常提交或同载荷幂等重放返回 `200`，修订号冲突/版本不匹配/异载荷冲突/冻结批次返回 `409`，格式错误返回 `400`
- `POST /api/v1/reformer/policies/rollback` -> 按 `target_revision` 回滚或按 `retract_batch_id` 撤回；成功返回 `200`，版本冲突返回 `409`，目标不存在返回 `404`
- `GET /api/v1/reformer/audit` -> `200` 返回近期对账与回滚冻结审计日志
