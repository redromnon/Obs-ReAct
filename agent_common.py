import re
from pathlib import Path
from typing import Callable

from jinja2 import Template

from agent_logging import initialize_log, write_to_log


def build_prompt_messages(
    task,
    prompt_template: str,
) -> list[dict]:
    """Render an agent prompt and split it into role-tagged chat messages."""
    prompt = Template(prompt_template.lstrip()).render(
        {"supervisor": task.supervisor, "instruction": task.instruction}
    )
    messages: list[dict] = []
    last_start = 0

    for match in re.finditer(r"(USER|ASSISTANT|SYSTEM):\n", prompt):
        last_end = match.start()
        if not messages and last_end != 0:
            raise ValueError(
                f"Start of the prompt has no assigned role: {prompt[:last_end]}"
            )
        if messages:
            messages[-1]["content"] = prompt[last_start:last_end]
        messages.append({"role": match.group(1).lower(), "content": None})
        last_start = match.end()

    if not messages:
        raise ValueError("Prompt does not contain a role marker.")
    messages[-1]["content"] = prompt[last_start:]
    return messages


def load_dataset_task_ids(dataset: str) -> list[str]:
    """Load task IDs and fail early when the requested dataset is empty."""
    from appworld import load_task_ids

    task_ids = load_task_ids(dataset)
    if not task_ids:
        raise RuntimeError(f"No tasks found in dataset: {dataset}")
    return task_ids


def run_task(
    task_id,
    test_count: int,
    *,
    experiment: str,
    max_interactions: int,
    log_dir: Path,
    agent_factory: Callable,
    state_sections: Callable,
) -> None:
    """Run, log, and evaluate one agent on an AppWorld task."""
    from appworld import AppWorld
    from solution_injection import inject_solution

    trace_path = log_dir / task_id / f"{experiment}_{test_count}_{task_id}.md"
    initialize_log(trace_path)

    print(f"Task ID: {task_id}")
    print(f"Experiment: {experiment}")
    print(f"Test Count: {test_count}")

    with AppWorld(
        task_id=task_id,
        experiment_name=experiment,
        ground_truth_mode="full",
    ) as world:
        goal = world.task.instruction
        print(goal)
        agent = agent_factory(world.task, goal)
        write_to_log(trace_path, "Goal", goal)
        output: str | None = None

        for index in range(max_interactions):
            code = agent.next_code_block(output)
            print("\n\n" + "%" * 20 + " CODE " + "%" * 20 + "\n" + code)
            write_to_log(trace_path, "Agent", code, index)

            output = inject_solution(code, world)
            if output is None:
                output = world.execute(code)

            print("\n\n" + "=" * 20 + " OUTPUT " + "=" * 20 + "\n" + output)
            for label, value in state_sections(agent):
                write_to_log(trace_path, label, value, index)
            write_to_log(trace_path, "Envrionment Response", output, index)

            if world.task_completed():
                print("\n\nTASK COMPLETED SUCCESSFULLY")
                break

        evaluation = world.evaluate()
        evaluation.report()
        result = evaluation.to_dict()
        print("\nEvaluation result:")
        write_to_log(trace_path, "Result", result)
        print(result)
