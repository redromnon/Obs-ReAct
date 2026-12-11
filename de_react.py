import os
from pathlib import Path
from appworld.task import Task

from llm import call_llm_parse, llm_parse_observations
from agent_common import build_prompt_messages, load_dataset_task_ids, run_task
from decision_model import Decision

from dotenv import load_dotenv
load_dotenv()

# ---------- Configuration ----------

EXPERIMENT = "de_react_runpod"
DATASET = "dev"
MAX_INTERACTIONS = 25


DECISION_MODEL_ENDPOINT = os.environ["DECISION_MODEL_ENDPOINT"]
if 'opencode' in DECISION_MODEL_ENDPOINT:
    DECISION_MODEL_NAME = "jev-1.13"
elif 'openrouter' in DECISION_MODEL_ENDPOINT:
    DECISION_MODEL_NAME= "perplexity/pplx-decider-v1.3:free"
else:
    DECISION_MODEL_NAME = 'local-model'
LOG_DIR = Path("logs") / "de-react" / DECISION_MODEL_NAME


# ---------- De-ReAct agent ----------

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
Return only the current plan in brief and code block in without Markdown fences in JSON.

# Requested Actions
If needed, I will ask you to perform a certain action or revise the current plan based on my observations.
You will need to incorporate this in your next plan.

USER:
My name is: Isaac Miller. My personal email is ismill@gmail.com and phone number is 6702907613.

Task:
{{ instruction }}
"""

class DecisionReactAgent:
    """A Decision ReAct Agent for AppWorld tasks."""

    def __init__(self, task: Task, goal: str):
        self.task = task
        self.history: list[dict] = self.prompt_messages()
        self.decision_model = Decision(GM_threshold=0.2)
        self.current_plan = ""
        self.current_decision = None
        self.goal = goal

    def prompt_messages(self) -> list[dict]:
        """Builds prompt messages for the agent to solve self.task.instruction"""
        return build_prompt_messages(self.task, PROMPT_TEMPLATE)

    def next_code_block(self, last_execution_output: str | None = None) -> str:
        """
        Asks Agent to generate next code block given last_execution_output and history.
        """

        environment_output = f"# ENVIRONMENT:\n {last_execution_output}"
        self.current_decision = None

        # Add the last execution output as the user response to the history
        if last_execution_output is not None:

            #Check if multiple observations found
            has_multiple_observations = self.decision_model.has_multiple_observations(last_execution_output)
            print("Has multiple observations? = " + str(has_multiple_observations))
            
            #Apply ODG (Observation Decision Gate) for solution injection
            if "solution" in last_execution_output and has_multiple_observations:
                parsed_observations = llm_parse_observations(last_execution_output)

                if parsed_observations:
                    result = self.decision_model.decide(
                        self.current_plan,
                        parsed_observations
                    )
                
                    print("\n" + "****DECISION RESULT: " + str(result) + "****")

                    #Check if observation is unexpected or task-revision found
                    if result is not None:
                        environment_output = f"{result}\n # ENVIRONMENT:\n{last_execution_output}"
                        self.current_decision = result

            #Default
            self.history.append({"role": "user", "content": environment_output})

        # Get the next code block based on the history.
        current_plan, code = call_llm_parse(self.history)
        self.current_plan = current_plan
        print("\n" + "****Current Plan:" + self.current_plan + "****")
        # Add plan and code block to history as the assistant response
        formatted_assistant_response = {'plan': current_plan, 'code': code}
        self.history.append({"role": "assistant", "content": str(formatted_assistant_response)})

        return code


# ---------- Run one task ----------

task_ids = load_dataset_task_ids(DATASET)

# Start with one task to control inference cost.

def run(task_id, test_count=1):
    run_task(
        task_id,
        test_count,
        experiment=EXPERIMENT,
        max_interactions=MAX_INTERACTIONS,
        log_dir=LOG_DIR,
        agent_factory=lambda task, goal: DecisionReactAgent(task, goal),
        state_sections=lambda agent: [
            ("Current Task", agent.current_plan),
            ("Decision", agent.current_decision),
        ],
    )
