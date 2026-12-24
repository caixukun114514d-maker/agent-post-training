from __future__ import annotations

from agent_posttrain.envs.tool_sandbox import (
    ID_TEMPLATES,
    OOD_TEMPLATES,
    check_dataset_leakage,
    generate_tool_sandbox_dataset,
    verify_oracle_solvability,
)


def test_task_generator_all_templates_oracle_100_percent_and_zero_leakage() -> None:
    bundle = generate_tool_sandbox_dataset(train_size=36, dev_size=18, ood_size=15, seed=1234)
    assert len(bundle.train) == 36
    assert len(bundle.dev_id) == 18
    assert len(bundle.test_ood) == 15

    # 覆盖全部 6 类 ID 模板与全部 3 类 OOD 模板
    assert {t.metadata["template"] for t in bundle.train} == set(ID_TEMPLATES)
    assert {t.metadata["template"] for t in bundle.dev_id} == set(ID_TEMPLATES)
    assert {t.metadata["template"] for t in bundle.test_ood} == set(OOD_TEMPLATES)

    # 零泄漏检查必须返回空错误列表
    assert check_dataset_leakage(bundle.train, bundle.dev_id, bundle.test_ood) == []

    # 100% Oracle 通关校验（共 69 题，零死题/错题）
    all_tasks = bundle.train + bundle.dev_id + bundle.test_ood
    passed, failed = verify_oracle_solvability(all_tasks, bundle.oracles)
    assert failed == []
    assert passed == len(all_tasks)
