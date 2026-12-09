"""Chapter 15, exercise 3: an undo window for confirmed refund requests."""

from __future__ import annotations

from dataclasses import dataclass, field

UNDO_SECONDS = 10 * 60


@dataclass
class UndoableRequests:
    created: dict[str, dict] = field(default_factory=dict)

    def create(self, invoice_id: str, amount_bdt: int, key: str, confirmed_by: str, now: float) -> dict:
        """Idempotent by key, as before; a cancelled key stays cancelled and needs a new proposal."""
        if key not in self.created:
            self.created[key] = {"invoice_id": invoice_id, "amount_bdt": amount_bdt,
                                 "confirmed_by": confirmed_by, "at": now, "status": "pending"}
        return self.created[key]

    def cancel(self, key: str, by: str, now: float) -> dict:
        r = self.created.get(key)
        if r is None:
            return {"error": "no such request"}
        if r["status"] == "cancelled":
            return r                                        # cancelling twice is still one cancel
        if now - r["at"] > UNDO_SECONDS:
            return {"error": "the undo window has closed; ask finance to reverse it"}
        r.update(status="cancelled", cancelled_by=by)
        return r

    def release(self, now: float) -> list[str]:
        """Requests whose window has passed go to finance; until then nothing has left the building."""
        out = []
        for key, r in self.created.items():
            if r["status"] == "pending" and now - r["at"] > UNDO_SECONDS:
                r["status"] = "sent"
                out.append(key)
        return out
