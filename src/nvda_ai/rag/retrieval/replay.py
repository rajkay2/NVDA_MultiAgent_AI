"""Independent, read-only verification of the financial calculation DAG."""

from .validated_financial import VERSION


def identity(s):
    return f"{s.ticker}/{s.accession}/{s.metric}/{s.period_start}/{s.period_end}"


def replay(audit, rows):
    sources = {}
    expected = {}
    for i, c in enumerate(audit.report.rows):
        if c.formula_version != VERSION:
            raise ValueError("Unknown formula version")
        if c.value is not None and c.decision != "withheld":
            expected[f"claim/{i}"] = c
        for p in c.components:
            for s in p.sources:
                if s.role == "input" and sources.setdefault(identity(s), s) != s:
                    raise ValueError("Source identity collision")
    active = set()
    seen = {}

    def visit(k):
        if k in active or k not in audit.nodes:
            raise ValueError("Cyclic or unresolved dependency")
        if k in seen:
            return seen[k]
        active.add(k)
        node = audit.nodes[k]
        op = node.operation
        args = node.inputs
        sizes = {
            "source": (0,),
            "ratio": (2,),
            "subtract": (2, 4),
            "growth": (2,),
            "sum": (4,),
            "signed_sum": (2,),
        }
        if len(args) not in sizes.get(op, ()) or len(set(args)) != len(args):
            raise ValueError("Invalid operation or arity")
        if op == "source":
            s = node.source
            if (
                not s
                or identity(s) != k
                or sources.get(k, s) != s
                or audit.source_records.get(k) != s.model_dump_json()
                or not s.accession
                or not s.source_url
                or max(s.filed, s.period_end) > audit.report.request.cutoff
            ):
                raise ValueError("Invalid or late source")
            amount, unit, issuer = s.amount, s.unit, s.ticker
        else:
            inputs = [visit(a) for a in args]
            amount, unit, issuer = inputs[0]
            if node.source or unit != "USD" or any(v[1:] != (unit, issuer) for v in inputs):
                raise ValueError("Incompatible calculation inputs")
            tail = sum(v[0] for v in inputs[1:])
            if op in ("growth", "ratio"):
                if tail <= 0:
                    raise ValueError("Invalid denominator")
                amount = 100 * (amount / tail - (1 if op == "growth" else 0))
                unit = "%"
            elif op == "subtract":
                amount -= tail
            else:
                amount += tail
        if amount != node.amount:
            raise ValueError("Replay mismatch")
        active.remove(k)
        seen[k] = amount, unit, issuer
        return seen[k]

    keys = [r["claim_id"] for r in rows]
    if (
        len(keys) != len(set(keys))
        or set(keys) != set(audit.roots)
        or set(keys) - {"change"} != set(expected)
    ):
        raise ValueError("Missing or extra claim")
    for row in rows:
        key = row["claim_id"]
        root = audit.roots[key]
        if row["dependency"] != root or visit(root) != (row["value"], row["unit"], row["issuer"]):
            raise ValueError("Release mismatch")
        if key == "change":
            op = {"percent_change": "growth", "absolute_change": "subtract"}.get(
                row["metric"].removeprefix(expected["claim/0"].metric + "_")
            )
            if audit.nodes[root].operation != op or audit.nodes[root].inputs != [
                audit.roots[f"claim/{i}"] for i in range(2)
            ]:
                raise ValueError("Incorrect change formula")
        else:
            c = expected[key]
            if any(
                row[k] != getattr(c, k)
                for k in (
                    "formula_version",
                    "start",
                    "end",
                    "scope",
                    "metric",
                    "value",
                    "issuer",
                    "unit",
                )
            ):
                raise ValueError("Claim mismatch")

            def leaves(k):
                return (
                    {k}
                    if audit.nodes[k].source
                    else set().union(*(leaves(a) for a in audit.nodes[k].inputs))
                )

            if leaves(root) != {
                identity(s) for p in c.components for s in p.sources if s.role == "input"
            }:
                raise ValueError("Wrong source set")
    for ids in audit.partial.values():
        for key in ids:
            visit(key)
    if seen.keys() != audit.nodes.keys():
        raise ValueError("Unreachable calculation")
    return len(seen)
