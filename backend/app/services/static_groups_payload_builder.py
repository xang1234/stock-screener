"""Static-site group payload assembly from a normalized group snapshot."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.schemas.groups import GroupRankResponse, GroupRankingsResponse, MoversResponse
from app.services.static_social_isolation import write_isolated_json


@dataclass(frozen=True)
class StaticGroupsSnapshot:
    date: str
    rankings: list[dict[str, Any]]
    movers: dict[str, Any]
    group_details: dict[str, Any]
    market: str
    rs_formula_version: str
    market_rs_run_id: int | None
    rs_as_of_date: str
    rs_universe_size: int | None


def build_static_groups_payload(
    snapshot: StaticGroupsSnapshot,
    *,
    generated_at: str,
    schema_version: str,
) -> dict[str, Any]:
    rs_metadata = {
        "rs_formula_version": snapshot.rs_formula_version,
        "rs_as_of_date": snapshot.rs_as_of_date,
        "rs_universe_size": snapshot.rs_universe_size,
    }
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "generated_at": generated_at,
        "available": True,
        "payload": {
            "rankings": GroupRankingsResponse(
                date=snapshot.date,
                total_groups=len(snapshot.rankings),
                rankings=[GroupRankResponse(**row) for row in snapshot.rankings],
                **rs_metadata,
            ).model_dump(mode="json"),
            "movers_period": snapshot.movers["period"],
            "movers": MoversResponse(
                period=snapshot.movers["period"],
                gainers=[
                    GroupRankResponse(**row)
                    for row in snapshot.movers.get("gainers", [])
                ],
                losers=[
                    GroupRankResponse(**row)
                    for row in snapshot.movers.get("losers", [])
                ],
                **rs_metadata,
            ).model_dump(mode="json"),
            "group_details": snapshot.group_details,
        },
    }
    payload["market"] = snapshot.market
    payload.update(
        {
            **rs_metadata,
            "market_rs_run_id": snapshot.market_rs_run_id,
        }
    )
    return payload


def split_group_details(
    payload: dict[str, Any], *, path_prefix: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the slim Groups index (no inline details) and each Group's detail by its path.

    The page needs only the rankings; a Group's detail (every constituent with
    two sparklines) loads when its dialog opens. File names are a slug plus a
    hash of the Group name, so they are URL-safe and two names never share one.
    """
    body = payload.get("payload") or {}
    if "group_details" not in body:
        return payload, {}
    paths: dict[str, str] = {}
    files: dict[str, Any] = {}
    for group, detail in body["group_details"].items():
        slug = re.sub(r"[^a-z0-9]+", "-", group.lower()).strip("-")
        digest = hashlib.sha256(group.encode("utf-8")).hexdigest()[:10]
        path = f"{path_prefix}/groups/details/{slug + '-' if slug else ''}{digest}.json"
        if path in files:
            raise ValueError(f"Group detail path collision: {path}")
        paths[group] = path
        files[path] = detail
    index_body = {key: value for key, value in body.items() if key != "group_details"}
    return {**payload, "payload": {**index_body, "group_detail_paths": paths}}, files


def write_static_groups_files(
    payload: dict[str, Any], *, output_dir: Path, path_prefix: Path
) -> dict[str, str]:
    """Write a market's Groups files and return its ``pages.groups`` descriptor.

    The page reads ``index_path``: rankings plus one detail file per Group.
    """
    groups_path = path_prefix / "groups.json"
    index_path = path_prefix / "groups_index.json"
    index, detail_files = split_group_details(payload, path_prefix=path_prefix.as_posix())
    # ponytail: groups.json keeps the full pre-split shape, every detail inline,
    # because stockscreen-mcp <= 0.5.0 reads pages.groups.path and looks a Group
    # up in it. Upgrade path (#960): release an MCP that reads index_path, let
    # installs move, then stop writing the inline details here.
    write_isolated_json(output_dir / groups_path, payload)
    write_isolated_json(output_dir / index_path, index)
    for detail_path, detail in detail_files.items():
        write_isolated_json(output_dir / detail_path, detail)
    return {"path": groups_path.as_posix(), "index_path": index_path.as_posix()}
