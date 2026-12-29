"""回归测试（Issue #2 防复发）：run_eval 与 submit 必须是同一条问答管线。

背景：submit.py 曾是 W1 占位实现（无查询增强、无重排、不支持 dense/hybrid），
与 run_eval.py 分叉，导致「提交文件复现不出评测分数」。修复后两脚本共用
src/rag/pipeline.py；本测试在合成基准上断言两入口逐行一致。

不依赖比赛数据与 API：
- 用 benchmarks/synthetic25（虚构语料，25 题）与 fast_local.yaml（本地规则 reader）；
- 增强/重排路径用 monkeypatch 的假 chat() 验证装配后两入口仍一致。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SYNTH = REPO / "benchmarks" / "synthetic25"


def _prepare(tmp_path: Path, config_name: str = "fast_local.yaml") -> tuple[Path, Path]:
    data = tmp_path / "data"
    shutil.copytree(SYNTH / "raw", data / "raw")
    shutil.copytree(SYNTH / "processed", data / "processed")
    # submit 读 test_Q.csv：合成基准只有 train_QA，复制一份作为 test_Q（只需 id/question/answer_unit）
    qa = pd.read_csv(data / "raw" / "train_QA.csv", encoding="utf-8-sig")
    qa[["id", "question", "answer_unit"]].to_csv(data / "raw" / "test_Q.csv", index=False)
    (tmp_path / "configs").mkdir()
    shutil.copy(REPO / "configs" / config_name, tmp_path / "configs" / config_name)
    return data, tmp_path / "configs" / config_name


def _run_both(tmp_path: Path, monkeypatch, config_name: str, limit: int = 0):
    """分别调用 run_eval.main() 与 submit.main()，返回两份预测 DataFrame。"""
    import scripts.run_eval as run_eval
    import scripts.submit as submit

    monkeypatch.setattr(run_eval, "REPO", tmp_path)
    monkeypatch.setattr(submit, "REPO", tmp_path)

    argv = ["run_eval.py", "--config", f"configs/{config_name}", "--split", "dev",
            "--scorer", str(SYNTH / "score_local.py"), "--no-score"]
    if limit:
        argv += ["--limit", str(limit)]
    monkeypatch.setattr(sys, "argv", argv)
    run_eval.main()
    run_dir = sorted((tmp_path / "experiments").glob(f"{_run_name(tmp_path, config_name)}_dev_*"))[-1]
    pred_eval = pd.read_csv(run_dir / "predictions.csv", encoding="utf-8-sig")

    out = tmp_path / "submit_out.csv"
    argv = ["submit.py", "--config", f"configs/{config_name}", "--out", str(out)]
    if limit:
        argv += ["--limit", str(limit)]
    monkeypatch.setattr(sys, "argv", argv)
    submit.main()
    pred_submit = pd.read_csv(out, encoding="utf-8-sig")
    return pred_eval, pred_submit


def _run_name(tmp_path: Path, config_name: str) -> str:
    import yaml
    return yaml.safe_load((tmp_path / "configs" / config_name).read_text(encoding="utf-8"))["run_name"]


def test_run_eval_and_submit_agree_on_local_reader(tmp_path, monkeypatch):
    """fast_local（无 LLM、无重排）：两入口逐行一致。"""
    _prepare(tmp_path)
    pred_eval, pred_submit = _run_both(tmp_path, monkeypatch, "fast_local.yaml")
    assert len(pred_eval) == 25
    pd.testing.assert_frame_equal(pred_eval.reset_index(drop=True),
                                  pred_submit.reset_index(drop=True))


def test_run_eval_and_submit_agree_with_augment_and_rerank(tmp_path, monkeypatch):
    """augment + cross-encoder 重排路径：两入口都真正装配并被调用，且输出一致。"""
    import src.augment.query_augment as qa
    import src.rag.generate as gen

    _prepare(tmp_path)
    cfg_path = tmp_path / "configs" / "aug_expansion_v3.yaml"
    shutil.copy(REPO / "configs" / "aug_expansion_v3.yaml", cfg_path)

    calls = {"augment": 0, "answer": 0}

    def fake_augment_chat(messages, system="", **kwargs):
        calls["augment"] += 1
        return "expanded query for retrieval"

    def fake_answer_chat(messages, system="", **kwargs):
        calls["answer"] += 1
        return json.dumps({"is_blank": False, "answer_value": "630", "answer_unit": "MWh",
                           "answer": "630 MWh.", "ref_ids": ["rill_heat"],
                           "supporting_materials": "630 MWh", "explanation": "stated in text"})

    monkeypatch.setattr(qa, "chat", fake_augment_chat)
    monkeypatch.setattr(gen, "chat", fake_answer_chat)

    pred_eval, pred_submit = _run_both(tmp_path, monkeypatch, "aug_expansion_v3.yaml", limit=4)
    assert calls["augment"] > 0, "查询增强未被调用（装配缺失）"
    assert calls["answer"] == 8, f"生成调用数应为 4 题×2 入口，实际 {calls['answer']}"
    pd.testing.assert_frame_equal(pred_eval.reset_index(drop=True),
                                  pred_submit.reset_index(drop=True))
    assert (pred_eval["answer_value"].astype(str) == "630").all()
