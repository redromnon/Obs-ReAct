import json
import os, uuid
import re
from pathlib import Path
from jinja2 import Template


from openai import OpenAI
from appworld import AppWorld, load_task_ids
from appworld.task import Task

from llm import call_llm_parse
from agent_logging import write_to_log
from solution_injection import inject_solution

# ---------- Configuration ----------

EXPERIMENT = "baseline_reflact_runpod"
DATASET = "dev"
MAX_INTERACTIONS = 30

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


# ---------- Baseline ReflAct agent ----------

PROMPT_TEMPLATE = """
SYSTEM:
I am your supervisor and you are an intelligent AI Assistant whose job is to achieve my day-to-day tasks.

To do this, you will need to interact with app/s (e.g., spotify, venmo, etc) using their associated APIs on my behalf. For this you will undertake a *multi-step conversation* using a python REPL environment. That is, you will write the python code and the environment will execute it and show you the result. This environment will let you interact with app/s using their associated APIs on my behalf.

# Environment API Details
Here are three key APIs that you need to know to get more information

## To get a list of apps that are available to you.
print(apis.api_docs.show_app_descriptions())

## To get the list of apis under any app listed above, e.g. supervisor
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

## To get the specification of a particular api, e.g. supervisor app's show_account_passwords
print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))

Each code execution will produce an output that you can use in subsequent calls. Using these APIs, you can now generate code, that the environment will execute, to solve the task.

# ReflAct Reasoning Protocol
At every turn, you must first reflect on the agent's current state and the environment output in relation to the overall task goal, and then generate the Python code for this turn.

# Instructions
You must:
- Discover available apps using apis.api_docs.
- Read API documentation before calling unfamiliar APIs.
- Use only the provided AppWorld APIs to interact with apps.
- Work in small steps and use execution outputs to guide your next action.
- Reuse variables from earlier code executions when appropriate.
- Consider all pages when an API returns paginated results.
- Avoid operating-system and external filesystem operations.
- When finished, call apis.supervisor.complete_task().
- If the task requests an answer, provide it as the answer argument.
- Do not claim completion unless you have completed the task.


# Response Format
Return your reflection in brief and code block in without Markdown fences in JSON.

USER:
My name is: Isaac Miller. My personal email is ismill@gmail.com and phone number is 6702907613.

Task:
{{ instruction }}
"""

PROMPT_TEMPLATE.format()

class MinimalReflactAgent:
    """A minimal ReflAct Agent for AppWorld tasks."""

    def __init__(self, task: Task):
        self.task = task
        self.history: list[dict] = self.prompt_messages()
        self.current_reflection = ""

    def prompt_messages(self) -> list[dict]:
        """Builds prompt messages for the agent to solve self.task.instruction"""
        # Populate the fields of the prompt template with the task details
        dictionary = {"supervisor": self.task.supervisor, "instruction": self.task.instruction}
        prompt = Template(PROMPT_TEMPLATE.lstrip()).render(dictionary)
        # Extract and return the OpenAI JSON formatted messages from the prompt
        messages: list[dict] = []
        last_start = 0
        for match in re.finditer("(USER|ASSISTANT|SYSTEM):\n", prompt):
            last_end = match.span()[0]
            if len(messages) == 0:
                if last_end != 0:
                    raise ValueError(
                        f"Start of the prompt has no assigned role: {prompt[:last_end]}"
                    )
            else:
                messages[-1]["content"] = prompt[last_start:last_end]
            mesg_type = match.group(1).lower()
            messages.append({"role": mesg_type, "content": None})
            last_start = match.span()[1]
        messages[-1]["content"] = prompt[last_start:]
        return messages

    def next_code_block(self, last_execution_output: str | None = None) -> str:
        """
        Asks Agent to generate next code block given last_execution_output and history.
        """

        if last_execution_output is not None:
            self.history.append({
                "role": "user",
                "content": (
                    "# ENVIRONMENT:\n"
                    + last_execution_output
                )
            })

        reflection, code = call_llm_parse(self.history, reflect=True)

        if not reflection or not code:
            raise RuntimeError(
                "Invalid ReflAct response: "
                "missing reflection or executable code."
            )

        self.current_reflection = reflection

        print(
            "\n**** Current Reflection: "
            + reflection
            + " ****"
        )

        self.history.append({
            "role": "assistant",
            "content": str({
                "reflection": reflection,
                "code": code
            })
        })

        return code


# ---------- Run one task ----------

task_ids = load_task_ids(DATASET)
if not task_ids:
    raise RuntimeError(f"No tasks found in dataset: {DATASET}")

# Start with one task to control inference cost.
def run(task_id, test_count=1):

    trace_path = LOG_DIR / f"{EXPERIMENT}_{test_count}_{task_id}.md"
    file = open(trace_path, mode="w")
    file.close()

    print(f"Task ID: {task_id}")
    print(f"Experiment: {EXPERIMENT}")
    print(f"Test Count: {test_count}")


    with AppWorld(
            task_id=task_id,
            experiment_name=EXPERIMENT,
            ground_truth_mode="full"
        ) as world:
            # Load the agent with the task to solve
            goal = world.task.instruction
            print(goal)
            agent = MinimalReflactAgent(world.task)
            write_to_log(trace_path, "Goal", goal)
            output: str | None = None

            #EXECUTE
            # Until the task is completed or max_interactions is reached
            for i in range(MAX_INTERACTIONS):
                # ask the agent to generate the code block based on the history.
                code = agent.next_code_block(output)
                print("\n\n" + "%" * 20 + " CODE " + "%" * 20 + "\n" + code)
                write_to_log(trace_path, "Agent", code, i)
                # execute the code in the world environment

                #Inject solution if solution api is called, otherwise perform world execute
                output = inject_solution(code, world)
                if output is None:
                    output = world.execute(code)
                
                print("\n\n" + "=" * 20 + " OUTPUT " + "=" * 20 + "\n" + output)
                write_to_log(trace_path, "Current Reflection", agent.current_reflection, i)
                write_to_log(trace_path, "Envrionment Response", output, i)
                # stop if agent has committed the task to be complete.
                if world.task_completed():
                    print("\n\n" + "TASK COMPLETED SUCESSFULLY")
                    break


            #EVALUATE
            evaluation = world.evaluate()
            evaluation.report()

            result = evaluation.to_dict()
            print("\nEvaluation result:")
            write_to_log(trace_path, "Result", result)
            print(result)