"""Deterministic round-wise resume scenario construction and O(N) scale workloads.

The builders encode the operational failure mode from the task brief: an infrared link
outage splits one furnace scan grid into several delivery rounds, packets arrive
out of order, retries reuse packet ids or re-wrap identical samples, empty tube
positions are explicit zero-contribution slots, and out-of-window supplements must be
rejected without touching the settled whole-furnace result.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from reformer_tube_acc.furnace_row_in.contracts import TubeSkinSample, WindowSpec

from .contracts import ResumePacket, RowExpectation

DEFAULT_BASE_TS_MS = 1_730_000_000_000
DEFAULT_WINDOW_END_OFFSET_MS = 60_000
DEFAULT_BANKS: tuple[str, ...] = ("BANK-N1", "BANK-N2", "BANK-S1")
DEFAULT_ROWS: tuple[str, ...] = ("ROW-A", "ROW-B", "ROW-C", "ROW-D")


def build_furnace_grid(
    *,
    banks: Sequence[str] = DEFAULT_BANKS,
    rows: Sequence[str] = DEFAULT_ROWS,
    tubes_per_row: int = 24,
    scan_seq: int = 1,
    base_ts_ms: int = DEFAULT_BASE_TS_MS,
    window_end_offset_ms: int = DEFAULT_WINDOW_END_OFFSET_MS,
    seed: int = 2611,
    empty_slots: Iterable[tuple[str, str, int]] = (),
    hot_spec: tuple[str, str, int, float, float] | None = None,
) -> list[TubeSkinSample]:
    """Build a deterministic canonical furnace tube grid.

    ``empty_slots`` positions are emitted as explicit ``slot_padded`` zero-contribution
    records (empty tube positions).  ``hot_spec`` optionally overrides one position with a
    high-temperature long-tail/quarantine observation.
    """
    rng = random.Random(seed)
    empty_set = set(empty_slots)
    hot_key = None
    hot_temp = 0.0
    hot_creep = 0.01
    if hot_spec is not None:
        hb, hr, ht, htemp, hcreep = hot_spec
        hot_key = (hb, hr, ht)
        hot_temp = float(htemp)
        hot_creep = float(hcreep)

    samples: list[TubeSkinSample] = []
    global_idx = 0
    for bank_i, bank in enumerate(banks):
        for row_i, row in enumerate(rows):
            for tube_no in range(1, tubes_per_row + 1):
                ts_ms = base_ts_ms + (global_idx % 40) * 50
                phase = ((tube_no * 7 + row_i * 3 + bank_i * 5) % 17) - 8
                skin = 920.0 + bank_i * 2.5 + row_i * 1.8 + phase * 1.7 + (tube_no % 5) * 0.45
                sc_ratio = 3.15 + ((tube_no % 9) - 4) * 0.04 + row_i * 0.01
                flue = 985.0 + phase * 1.8 + bank_i
                pressure = 3.05 + (tube_no % 7) * 0.03 + row_i * 0.005
                firing = 76.0 + (tube_no % 11) * 0.9 + bank_i * 0.4
                creep = 0.015 * (skin - 920.0) - 0.08 * (sc_ratio - 3.15)

                if (bank, row, tube_no) in empty_set:
                    samples.append(
                        TubeSkinSample(
                            bank_id=bank,
                            row_code=row,
                            tube_no=tube_no,
                            scan_seq=scan_seq,
                            ts_ms=ts_ms,
                            skin_temp_c=0.0,
                            steam_carbon_ratio=0.0,
                            flue_gas_temp_c=0.0,
                            tube_pressure_mpa=0.0,
                            burner_firing_pct=0.0,
                            creep_damage_rate=0.0,
                            slot_padded=True,
                        )
                    )
                    global_idx += 1
                    continue

                if hot_key == (bank, row, tube_no):
                    skin = hot_temp
                    creep = hot_creep
                    sc_ratio = 3.1
                    flue = 995.0
                    pressure = 3.1
                    firing = 82.0

                # Small deterministic measurement jitter (kept inside the window).
                skin += rng.uniform(-0.05, 0.05)
                samples.append(
                    TubeSkinSample(
                        bank_id=bank,
                        row_code=row,
                        tube_no=tube_no,
                        scan_seq=scan_seq,
                        ts_ms=ts_ms,
                        skin_temp_c=round(skin, 4),
                        steam_carbon_ratio=round(sc_ratio, 4),
                        flue_gas_temp_c=round(flue, 3),
                        tube_pressure_mpa=round(pressure, 4),
                        burner_firing_pct=round(firing, 3),
                        creep_damage_rate=round(creep, 6),
                        slot_padded=False,
                    )
                )
                global_idx += 1
    samples.sort(key=lambda s: (s.bank_id, s.row_code, s.tube_no, s.scan_seq, s.ts_ms))
    return samples


def manifest_from_grid(
    samples: Sequence[TubeSkinSample],
    *,
    scan_seq: int = 1,
) -> tuple[RowExpectation, ...]:
    """Derive row grid expectations from a canonical sample grid (including empty slots)."""
    groups: dict[tuple[str, str], set[int]] = {}
    for sample in samples:
        if sample.scan_seq != scan_seq:
            continue
        groups.setdefault((sample.bank_id, sample.row_code), set()).add(sample.tube_no)
    rows: list[RowExpectation] = []
    for (bank, row), tubes in sorted(groups.items()):
        rows.append(
            RowExpectation(
                bank_id=bank,
                row_code=row,
                tube_nos=tuple(sorted(tubes)),
                scan_seq=scan_seq,
            )
        )
    return tuple(rows)


def split_into_packets(
    samples: Sequence[TubeSkinSample],
    *,
    packet_size: int = 32,
    seed: int = 7,
    prefix: str = "resume-pkt",
    shuffle_samples: bool = True,
    shuffle_packets: bool = True,
    start_index: int = 0,
) -> list[ResumePacket]:
    """Split samples into deterministically shuffled fragmented continuation packets."""
    rng = random.Random(seed)
    items = list(samples)
    if shuffle_samples:
        rng.shuffle(items)
    chunks: list[list[TubeSkinSample]] = [
        items[i : i + packet_size] for i in range(0, len(items), packet_size)
    ]
    packet_order = list(range(len(chunks)))
    if shuffle_packets and len(packet_order) > 1:
        rng.shuffle(packet_order)
    packets: list[ResumePacket] = []
    for order_pos, chunk_idx in enumerate(packet_order):
        chunk = chunks[chunk_idx]
        packets.append(
            ResumePacket(
                packet_id=f"{prefix}-{start_index + order_pos:04d}",
                samples=tuple(chunk),
                round_seq=(order_pos % 3) + 1,
                chunk_index=order_pos,
                chunk_total=len(chunks),
                attempt=1,
            )
        )
    return packets


def rewrap_packet(
    packet: ResumePacket,
    *,
    new_packet_id: str | None = None,
    attempt: int = 2,
    round_seq: int | None = None,
) -> ResumePacket:
    """Simulate a client retry that re-wraps identical samples under a new packet id."""
    return ResumePacket(
        packet_id=new_packet_id or f"{packet.packet_id}-retry",
        samples=packet.samples,
        round_seq=packet.round_seq if round_seq is None else round_seq,
        chunk_index=packet.chunk_index,
        chunk_total=packet.chunk_total,
        attempt=attempt,
    )


def build_out_of_window_junk(
    *,
    base_ts_ms: int = DEFAULT_BASE_TS_MS,
    window_end_ms: int = DEFAULT_BASE_TS_MS + DEFAULT_WINDOW_END_OFFSET_MS,
) -> list[Any]:
    """Build suplemental junk that must be rejected by the time-window guard."""
    return [
        TubeSkinSample(
            "BANK-N1", "ROW-A", 901, 1, window_end_ms + 9999,
            930.0, 3.2, 985.0, 3.1, 78.0, 0.01,
        ),
        TubeSkinSample(
            "BANK-N1", "ROW-A", 902, 1, base_ts_ms - 99_999,
            930.0, 3.2, 985.0, 3.1, 78.0, 0.01,
        ),
        {
            # Malformed record missing required measurement fields.
            "bank_id": "BANK-N1",
            "row_code": "ROW-A",
            "tube_no": 903,
            "scan_seq": 1,
        },
    ]


@dataclass(frozen=True)
class ResumeDeliveryPhase:
    """One ordered delivery wave of continuation packets."""

    label: str
    packets: tuple[ResumePacket, ...]


@dataclass(frozen=True)
class ResumeScenario:
    """A complete deterministic resume fault scenario with scripted delivery phases."""

    resume_id: str
    window: WindowSpec
    manifest_rows: tuple[RowExpectation, ...]
    canonical_samples: tuple[TubeSkinSample, ...]
    phases: tuple[ResumeDeliveryPhase, ...]
    junk_items: tuple[Any, ...]
    held_row_keys: tuple[tuple[str, str], ...]
    rewrapped_duplicate_count: int = 0
    same_id_replay_count: int = 0
    details: dict[str, Any] = field(default_factory=dict)


def build_standard_resume_scenario(
    *,
    resume_id: str = "resume-standard-2611",
    banks: Sequence[str] = DEFAULT_BANKS,
    rows: Sequence[str] = DEFAULT_ROWS,
    tubes_per_row: int = 24,
    base_ts_ms: int = DEFAULT_BASE_TS_MS,
    late_grace_ms: int = 5000,
    packet_size: int = 32,
    seed: int = 2611,
) -> ResumeScenario:
    """Construct the headline scenario: partial rows suspended, then complete once.

    Scripted waves:
      1. All rows except one held row arrive as scrambled fragmented packets (half furnace).
      2. The held row is补齐 in two waves; a re-wrapped retry of six earlier samples rides
         along with the first held-row wave; a same-id replay of an earlier packet follows.
      3. The final held-row packet completes the grid and triggers the single settlement.
      4. Post-settlement same-id replays are idempotent packet replays.
    Out-of-window / malformed supplements are carried as a final junk packet.
    """
    window_end = base_ts_ms + DEFAULT_WINDOW_END_OFFSET_MS
    window = WindowSpec(base_ts_ms, window_end, late_grace_ms=late_grace_ms)

    empty_slots = (
        ("BANK-N1", "ROW-A", 5),
        ("BANK-S1", "ROW-D", 13),
    )
    canonical = build_furnace_grid(
        banks=banks,
        rows=rows,
        tubes_per_row=tubes_per_row,
        base_ts_ms=base_ts_ms,
        window_end_offset_ms=DEFAULT_WINDOW_END_OFFSET_MS,
        seed=seed,
        empty_slots=empty_slots,
    )
    manifest_rows = manifest_from_grid(canonical)

    held_row = ("BANK-N2", "ROW-C")
    held_samples = [
        s for s in canonical if (s.bank_id, s.row_code) == held_row and not s.slot_padded
    ]
    # Empty-slot filter above keeps the held row without empties in this script.
    rest_samples = [s for s in canonical if (s.bank_id, s.row_code) != held_row]

    phase1_packets = split_into_packets(
        rest_samples, packet_size=packet_size, seed=seed + 1, prefix="wave1"
    )

    held_first = held_samples[: tubes_per_row // 2]
    held_second = held_samples[tubes_per_row // 2 :]
    held_packets_a = split_into_packets(
        held_first, packet_size=12, seed=seed + 2, prefix="wave2a", shuffle_packets=False
    )
    held_packets_b = split_into_packets(
        held_second, packet_size=12, seed=seed + 3, prefix="wave2b", shuffle_packets=False
    )

    # Six earlier samples re-sent under a brand-new packet id (retry after timeout).
    retry_source = phase1_packets[0].samples[:6]
    rewrap = ResumePacket(
        packet_id="wave1-rewrap-retry-0001",
        samples=tuple(retry_source),
        round_seq=9,
        chunk_index=0,
        chunk_total=1,
        attempt=2,
    )
    # Same-id immediate retry of the first held-row packet (client redelivery).
    same_id_replay = held_packets_a[0]

    junk_packet = ResumePacket(
        packet_id="wave-junk-oow",
        samples=tuple(build_out_of_window_junk(base_ts_ms=base_ts_ms, window_end_ms=window_end)),
        round_seq=7,
        attempt=1,
    )

    phase1 = ResumeDeliveryPhase(label="partial-half-furnace", packets=tuple(phase1_packets))
    phase2 = ResumeDeliveryPhase(
        label="row-fill-first-wave-with-retries-and-oow",
        packets=tuple(list(held_packets_a) + [rewrap, same_id_replay, junk_packet]),
    )
    phase3 = ResumeDeliveryPhase(label="row-fill-final-wave", packets=tuple(held_packets_b))
    phase4 = ResumeDeliveryPhase(label="post-settlement-same-id-replays", packets=(
        ResumePacket(
            packet_id=phase1_packets[0].packet_id,
            samples=phase1_packets[0].samples,
            round_seq=phase1_packets[0].round_seq,
            chunk_index=phase1_packets[0].chunk_index,
            chunk_total=phase1_packets[0].chunk_total,
            attempt=2,
        ),
        ResumePacket(
            packet_id=rewrap.packet_id,
            samples=rewrap.samples,
            round_seq=rewrap.round_seq,
            chunk_index=rewrap.chunk_index,
            chunk_total=rewrap.chunk_total,
            attempt=3,
        ),
    ))

    return ResumeScenario(
        resume_id=resume_id,
        window=window,
        manifest_rows=manifest_rows,
        canonical_samples=tuple(canonical),
        phases=(phase1, phase2, phase3, phase4),
        junk_items=tuple(junk_packet.samples),
        held_row_keys=(held_row,),
        rewrapped_duplicate_count=len(retry_source),
        same_id_replay_count=3,
        details={
            "total_positions": len(canonical),
            "phase1_packets": len(phase1_packets),
            "held_row_samples": len(held_samples),
            "empty_slots": list(empty_slots),
        },
    )


def build_scale_workload(
    items: int = 1000,
    *,
    tubes_per_row: int = 25,
    base_ts_ms: int = DEFAULT_BASE_TS_MS,
    seed: int = 77,
) -> tuple[WindowSpec, tuple[RowExpectation, ...], tuple[ResumePacket, ...], int]:
    """Build a ~``items``-tube fragmented resume workload with one re-wrapped retry.

    Returns ``(window, manifest_rows, packets, duplicate_retry_samples)``.
    """
    target_groups = max(1, int(round(items / tubes_per_row)))
    bank_count = min(5, max(1, target_groups // 4))
    row_count = max(1, (target_groups + bank_count - 1) // bank_count)
    banks = tuple(f"BANK-SC{i+1}" for i in range(bank_count))
    rows = tuple(f"ROW-S{c+1}" for c in range(row_count))
    grid = build_furnace_grid(
        banks=banks,
        rows=rows,
        tubes_per_row=tubes_per_row,
        base_ts_ms=base_ts_ms,
        seed=seed,
    )
    window = WindowSpec(base_ts_ms, base_ts_ms + DEFAULT_WINDOW_END_OFFSET_MS, 5000)
    manifest = manifest_from_grid(grid)
    packets = split_into_packets(
        grid, packet_size=64, seed=seed + 1, prefix="scale-pkt", shuffle_packets=True
    )
    # Add a re-wrapped retry of eight samples from the first packet.
    retry_samples = packets[0].samples[:8]
    retry = rewrap_packet(packets[0], new_packet_id="scale-rewrap-retry", attempt=2)
    # Replace the retry's sample set with the eight-sample subset (identical keys).
    retry = ResumePacket(
        packet_id="scale-rewrap-retry",
        samples=tuple(retry_samples),
        round_seq=9,
        attempt=2,
    )
    return window, manifest, tuple(list(packets) + [retry]), len(retry_samples)
