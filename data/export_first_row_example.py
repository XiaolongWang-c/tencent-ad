import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOC_DIR = ROOT / "document"
PARQUET_PATH = DATA_DIR / "demo_1000.parquet"
RAW_JSON_PATH = DATA_DIR / "first_row_raw.json"
GROUPED_JSON_PATH = DATA_DIR / "first_row_grouped.json"
README_PATH = DOC_DIR / "first_row_view_guide.md"


def group_columns(row_dict: dict) -> dict:
    grouped = {
        "sample_identity": {},
        "user_features": {},
        "item_features": {},
        "domain_sequences": {},
    }

    for key in ["user_id", "item_id", "label_type", "timestamp", "label_time"]:
        grouped["sample_identity"][key] = row_dict[key]

    for key, value in row_dict.items():
        if key.startswith("user_int_feats_") or key.startswith("user_dense_feats_"):
            grouped["user_features"][key] = value
        elif key.startswith("item_int_feats_"):
            grouped["item_features"][key] = value
        elif key.startswith("domain_"):
            domain_name = key.split("_seq_")[0]
            grouped["domain_sequences"].setdefault(domain_name, {})
            grouped["domain_sequences"][domain_name][key] = value

    return grouped


def build_preview(grouped: dict) -> dict:
    preview = {}
    for domain_name, cols in grouped["domain_sequences"].items():
        ordered_keys = sorted(cols.keys(), key=lambda x: int(x.split("_")[-1]))
        sequences = [cols[k] for k in ordered_keys]
        event_count = min(len(seq) for seq in sequences if seq is not None)
        preview[domain_name] = {
            "columns": ordered_keys,
            "first_8_aligned_events": [],
            "event_count": event_count,
        }
        for i in range(min(8, event_count)):
            preview[domain_name]["first_8_aligned_events"].append(
                {
                    "position": i,
                    "values_by_column": {
                        key: cols[key][i] if cols[key] is not None else None
                        for key in ordered_keys
                    },
                }
            )
    return preview


def main() -> None:
    con = duckdb.connect()
    cur = con.execute(f"SELECT * FROM '{PARQUET_PATH.as_posix()}' LIMIT 1")
    columns = [d[0] for d in cur.description]
    row = cur.fetchone()
    row_dict = dict(zip(columns, row))

    grouped = group_columns(row_dict)
    grouped["sequence_preview"] = build_preview(grouped)

    RAW_JSON_PATH.write_text(
        json.dumps(row_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    GROUPED_JSON_PATH.write_text(
        json.dumps(grouped, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    README_PATH.write_text(
        "\n".join(
            [
                "# First Row 查看说明",
                "",
                "生成了两个文件：",
                "",
                f"- `{RAW_JSON_PATH.name}`：第 1 条样本的原始扁平字段",
                f"- `{GROUPED_JSON_PATH.name}`：按 sample / user / item / domain sequences 重组后的结构",
                "",
                "重点看法：",
                "",
                "- `sample_identity`：当前这一行样本本身",
                "- `user_features`：当前用户侧非序列特征",
                "- `item_features`：当前候选 item 特征",
                "- `domain_sequences`：用户过去的多域历史行为序列",
                "- `sequence_preview`：我把每个 domain 前 8 个位置按“同一事件位置对齐”展开，便于观察",
                "",
                "阅读顺序建议：",
                "",
                f"1. 先看 `{GROUPED_JSON_PATH.name}` 里的 `sample_identity`",
                "2. 再看 `item_features` 和 `user_features`",
                "3. 最后看 `sequence_preview`，理解“同一个位置就是同一个历史事件”",
            ]
        ),
        encoding="utf-8",
    )

    print(f"wrote: {RAW_JSON_PATH}")
    print(f"wrote: {GROUPED_JSON_PATH}")
    print(f"wrote: {README_PATH}")


if __name__ == "__main__":
    main()
