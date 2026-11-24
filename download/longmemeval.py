"""
Descarga LongMemEval-S

tutorial: https://huggingface.co/docs/huggingface_hub/guides/download

https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json

python -m download.longmemeval
"""
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="xiaowu0162/longmemeval-cleaned",
    filename="longmemeval_s_cleaned.json",
    repo_type="dataset",
    revision="98d7416c24c778c2fee6e6f3006e7a073259d48f",
    local_dir="data/longmemeval",
)
print(path)