import os, requests, math, numpy as np
from dotenv import load_dotenv

load_dotenv()

class Decision:

    def __init__(self, GM_threshold=0.5):
        self.url = os.environ["DECISION_MODEL_ENDPOINT"]
        #self.url = "https://o4el4c3s1tuku9-8080.proxy.runpod.net/v1/systemone"

        self.headers = {
            "Authorization": f"Bearer {os.environ['OPENCODE_API_KEY' if 'opencode' in self.url else 'OPENROUTER_API_KEY'] }",
            "Content-Type": "application/json",
        }

        if 'opencode' in self.url:
            self.model = "jev-1.13"
        elif 'openrouter' in self.url:
            self.model = "perplexity/pplx-decider-v1.3:free"
        else:
            self.model = 'local-model'
        print("USING:", self.model)

        self.GM_threshold = GM_threshold

        self.questions = {
            "unexpected": {
                "type": "noul",
                "instructions": "Can this environment resource be classified as unexpected in terms of the plan?"
            },
            "useful": {
                "type": "noul",
                "instructions": "Can this environment resource be classified as useful to solving the plan?"
            },
            "revision": {
                "type": "noul",
                "instructions": "Does this environment resource introduce a new change or warrant a plan revision?"
            }
        }

    def _test_connection(self):

        pass

    def get_highest_GM(self, GM_scores: list):

        return np.argmax(GM_scores), np.max(GM_scores)
    
    def has_multiple_observations(self, env_output: str) -> bool:

        payload = {
            "model": self.model,
            "state": {"environment_output": env_output[0:300]},
            "questions": {
                "multiple_obs": {
                    "type": "noul",
                    "instructions": "Does the environment output contain multiple observations or choices?"
                }
            }
        }

        response = requests.post(self.url, json=payload, headers=self.headers)
        response.raise_for_status()

        answers = response.json()['answers']

        if answers["multiple_obs"].get("noul", 0) > 0.5:
            return True
        else:
            return False


    def decide(self, task: str, observations: dict):

        GM_scores = []

        #List compression
        observations_list = [{key: value} for key, value in observations.items()]

        state = {
            "agent": {
                "plan": task,
            }
        }

        #Evaluate every observation
        for obs_name, obs_desc in observations.items():

            #Add the observation
            state["environment_observation"] = {
                "name": obs_name, 
                "description": obs_desc 
            }

            payload = {
                "model": self.model,

                "state": state,

                "questions": self.questions
                
            }


            response = requests.post(self.url, json=payload, headers=self.headers)
            response.raise_for_status()

            answers = response.json()['answers']

            #Calculate geometric mean score
            product = 1
                        
            for key in ["unexpected", "revision", "useful"]:
                product *= answers.get(key, {}).get("noul", 0)

            GM = product ** (1/3)
            GM_scores.append(GM)

        #Flag obs with highest score
        #print(GM_scores)
        obs_GM_id, obs_GM_score = self.get_highest_GM(GM_scores)

        print(f"GM: Name={observations_list[obs_GM_id]}, Score={obs_GM_score}")


        if obs_GM_score >= self.GM_threshold:

            return f"# PLAN REVISION\n Revise your current plan. Consider using the following resource from the environment in your next plan: {observations_list[obs_GM_id]}"

        else:
            return None

if __name__ == '__main__':

    from testing.simple_decision_tests import TEST_CASES

    test_case = TEST_CASES[1]

    decision_model = Decision()

    result = decision_model.decide(
        test_case['task'],
        test_case['observations']
    )

    print(result)
