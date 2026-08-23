"""
rca_engine.py — Deterministic RCA analysis implementing the playbook exactly.
No LLM calls here. Takes raw data rows, returns structured results.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd


# ---------------------------------------------------------------------------
# Playbook thresholds (single source of truth)
# ---------------------------------------------------------------------------

DEMAND_SPIKE_THRESHOLD = 1.10   # total_orders > projection * 1.10
BOOKING_GAP_THRESHOLD  = 0.90   # current_capacity_booked < 0.90
UTIL_GAP_THRESHOLD     = 0.85   # man_hour < 0.85
SUSTAINED_PILEUP_HOURS = 3      # consecutive pileup hours to flag as sustained


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class HourRCA:
    """RCA result for a single store-hour."""
    store: str
    hour: int
    slot_name: str
    slot_type: str

    # Order metrics
    total_orders: int
    breached_count: int
    breached_rate: float
    avg_or2a: float
    is_problem_hour: bool

    # Check 1 — Demand
    demand_spike: bool
    total_orders_val: int
    order_projection: float
    demand_ratio: float           # actual / projected
    demand_excess_pct: float      # (ratio - 1) * 100

    # Check 2 — Pileup
    pileup: bool
    pileup_count: int
    sustained_pileup: bool

    # Check 3a — Booking
    booking_gap: bool
    current_size: int
    booked_size: int
    current_capacity_booked: float

    # Check 3b — Utilization
    utilization_gap: bool
    man_hour: float
    noshow_count: int

    # Summary
    root_causes: List[str] = field(default_factory=list)
    summary_text: str = ""

    def format(self, threshold_min: float = 0) -> str:
        """Render this hour in the exact playbook output format."""
        hour_label = int(self.hour)
        lines = [
            f"### {self.store} — Hour {hour_label} — avg OR2A: {self.avg_or2a:.2f} min",
            "",
        ]

        # Check 1
        spike_label = "YES" if self.demand_spike else "NO"
        proj = self.order_projection
        sign = "+" if self.demand_excess_pct >= 0 else ""
        lines.append(
            f"1. Demand Spike: {spike_label} — "
            f"{self.total_orders_val} orders vs {proj:.0f} projected "
            f"({sign}{self.demand_excess_pct:.1f}%)"
        )

        # Check 2
        pileup_label = "YES" if self.pileup else "NO"
        sustained_tag = " [+ SUSTAINED]" if self.sustained_pileup else ""
        lines.append(
            f"2. Pileup: {pileup_label} — "
            f"{self.pileup_count} orders carried from previous hour{sustained_tag}"
        )

        # Check 3
        lines.append("3. Supply:")
        booking_pct = self.current_capacity_booked * 100
        lines.append(
            f"   a. Booking: {self.booked_size} of {self.current_size} slots booked "
            f"({booking_pct:.1f}%)"
        )
        lines.append(
            f"   b. Utilization: man_hour ratio {self.man_hour:.2f} "
            f"({self.noshow_count} no-shows)"
        )

        # Summary
        causes = ", ".join(self.root_causes) if self.root_causes else "no single root cause identified"
        lines.append("")
        lines.append(
            f"**Summary**: OR2A was {self.avg_or2a:.2f} min over threshold "
            f"due to {causes}."
        )

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class RCAEngine:

    @staticmethod
    def analyze_hour(
        row: pd.Series,
        pileup_history: List[bool],   # pileup_flag for preceding hours in order
    ) -> HourRCA:
        """Run all three checks for one hour row."""

        # --- Check 1: Demand spike ---
        total_orders = int(row["total_orders"])
        projection   = float(row["order_projection"]) if row["order_projection"] else 0.0
        if projection > 0:
            ratio       = total_orders / projection
            excess_pct  = (ratio - 1) * 100
        else:
            ratio      = float("inf")
            excess_pct = float("inf")
        demand_spike = ratio > DEMAND_SPIKE_THRESHOLD

        # --- Check 2: Pileup ---
        pileup      = bool(row["pileup_flag"] == 1)
        pileup_count = int(row["pileup_count"])

        # Sustained = current hour + at least 2 previous consecutive hours all had pileup
        recent = pileup_history[-(SUSTAINED_PILEUP_HOURS - 1):]
        sustained = pileup and len(recent) >= (SUSTAINED_PILEUP_HOURS - 1) and all(recent)

        # --- Check 3: Supply ---
        ccb = row["current_capacity_booked"]
        # Handle NULL (booked_hours = 0)
        man_hour = row["man_hour"] if pd.notna(row["man_hour"]) else 1.0

        booking_gap     = bool(pd.notna(ccb) and ccb < BOOKING_GAP_THRESHOLD)
        utilization_gap = bool(man_hour < UTIL_GAP_THRESHOLD)

        # --- Root causes ---
        root_causes: List[str] = []
        if demand_spike:
            root_causes.append("Demand Spike")
        if sustained:
            root_causes.append("Sustained Pileup")
        elif pileup:
            root_causes.append("Pileup")
        if booking_gap:
            root_causes.append("Booking Gap")
        if utilization_gap:
            root_causes.append("Utilization Gap")

        avg_or2a = float(row["avg_or2a"]) if pd.notna(row["avg_or2a"]) else 0.0

        summary = (
            f"OR2A was {avg_or2a:.2f} min over threshold due to "
            + (", ".join(root_causes) if root_causes else "no identified root cause")
            + "."
        )

        return HourRCA(
            store=str(row["store"]) if "store" in row.index else "",
            hour=int(row["hour"]),
            slot_name=str(row.get("slot_name", "")),
            slot_type=str(row.get("slot_type", "")),
            total_orders=total_orders,
            breached_count=int(row["breached_count"]),
            breached_rate=float(row["breached_rate"]),
            avg_or2a=avg_or2a,
            is_problem_hour=bool(row["is_problem_hour"] == 1),
            demand_spike=demand_spike,
            total_orders_val=total_orders,
            order_projection=projection,
            demand_ratio=ratio if ratio != float("inf") else -1,
            demand_excess_pct=excess_pct if excess_pct != float("inf") else 999,
            pileup=pileup,
            pileup_count=pileup_count,
            sustained_pileup=sustained,
            booking_gap=booking_gap,
            current_size=int(row["current_size"]),
            booked_size=int(row["booked_size"]),
            current_capacity_booked=float(ccb) if pd.notna(ccb) else 0.0,
            utilization_gap=utilization_gap,
            man_hour=man_hour,
            noshow_count=int(row["noshow_count"]),
            root_causes=root_causes,
            summary_text=summary,
        )

    @classmethod
    def analyze_store_day(cls, data: list[dict]) -> List[HourRCA]:
        """
        Run RCA for all hours in a store-day.
        `data` is a list of dicts as returned by get_store_rca MCP tool.
        Returns hours sorted by hour number.
        """
        if not data:
            return []

        df = pd.DataFrame(data).sort_values("hour").reset_index(drop=True)

        results: List[HourRCA] = []
        pileup_history: List[bool] = []

        for _, row in df.iterrows():
            result = cls.analyze_hour(row, pileup_history)
            pileup_history.append(result.pileup)
            results.append(result)

        return results

    @classmethod
    def format_store_day_report(
        cls,
        results: List[HourRCA],
        store: str,
        date: str,
        only_problem_hours: bool = True,
    ) -> str:
        """
        Full markdown report for a store-day.
        If only_problem_hours=True, only formats hours where is_problem_hour=1.
        Always shows the top-level summary stats.
        """
        if not results:
            return f"No data found for store **{store}** on {date}."

        total_orders   = sum(r.total_orders for r in results)
        total_breached = sum(r.breached_count for r in results)
        w_breach_rate  = total_breached / total_orders if total_orders else 0
        w_avg_or2a     = (
            sum(r.avg_or2a * r.total_orders for r in results) / total_orders
            if total_orders else 0
        )
        problem_hours  = [r for r in results if r.is_problem_hour]

        lines = [
            f"## {store} — {date}",
            "",
            f"- **Total orders**: {total_orders}",
            f"- **Weighted breach rate**: {w_breach_rate:.1%}",
            f"- **Weighted avg OR2A**: {w_avg_or2a:.2f} min",
            f"- **Problem hours**: {len(problem_hours)} of {len(results)}",
            "",
        ]

        target = problem_hours if only_problem_hours else results

        if not target:
            lines.append("✅ No problem hours found for this store-day.")
            return "\n".join(lines)

        lines.append("---")
        lines.append("")
        for r in target:
            lines.append(r.format())
            lines.append("")

        return "\n".join(lines)

    @classmethod
    def format_city_day_report(cls, rows: list[dict], city: str, date: str) -> str:
        """
        Summary report across all stores in a city for a day.
        `rows` is what get_city_day_summary returns.
        """
        if not rows:
            return f"No data found for city **{city}** on {date}."

        df = pd.DataFrame(rows)
        total_stores   = len(df)
        problem_stores = int((df["problem_hours"] > 0).sum())
        total_orders   = int(df["total_orders"].sum())
        total_breached = int(df["total_breached"].sum())
        city_breach    = total_breached / total_orders if total_orders else 0

        lines = [
            f"## {city} — {date}",
            "",
            f"- **Stores operating**: {total_stores}",
            f"- **Stores with problem hours**: {problem_stores}",
            f"- **City-level breach rate**: {city_breach:.1%}",
            f"- **Total orders**: {total_orders}",
            "",
            "### Store Breakdown (worst first)",
            "",
            "| Store | Orders | Breach Rate | Problem Hours | Avg OR2A |",
            "|-------|--------|-------------|---------------|----------|",
        ]

        for _, row in df.iterrows():
            br   = row["weighted_breach_rate"] or 0
            or2a = row["weighted_avg_or2a"] or 0
            lines.append(
                f"| {row['store']} | {int(row['total_orders'])} | "
                f"{br:.1%} | {int(row['problem_hours'])} | {or2a:.1f} min |"
            )

        return "\n".join(lines)
