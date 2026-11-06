import os, requests, math, numpy as np
from dotenv import load_dotenv

load_dotenv()

class Decision:

    def __init__(self, G_threshold=0.5, R_threshold=0.6):
        self.url = os.environ["DECISION_MODEL_ENDPOINT"]
        #self.url = "https://o4el4c3s1tuku9-8080.proxy.runpod.net/v1/systemone"
        
        self.model = "pplx-decider"

        self.G_threshold = G_threshold
        self.R_threshold = R_threshold

        self.questions = {
            "unexpected": {
                "type": "noul",
                "instructions": "Can this observation be classified as unexpected in terms of the plan?"
            },
            "useful": {
                "type": "noul",
                "instructions": "Can this observation be classified as useful to solving the plan?"
            },
            "revision": {
                "type": "noul",
                "instructions": "Does this observation introduce a new change or warrant a revision?"
            }
        }

    def _test_connection(self):

        pass

    def get_highest_G(self, G_scores: list):

        return np.argmax(G_scores), np.max(G_scores)

    def get_highest_R(self, R_scores: list):
    
        return np.argmax(R_scores), np.max(R_scores)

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

        response = requests.post(self.url, json=payload)
        response.raise_for_status()

        answers = response.json()['answers']

        if answers["multiple_obs"].get("noul", 0) > 0.5:
            return True
        else:
            return False


    def decide(self, task: str, observations: dict):

        G_scores = []
        R_scores = []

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
            state["observation"] = {
                "name": obs_name, 
                "description": obs_desc 
            }

            payload = {
                #"model": self.model,

                "state": state,

                "questions": self.questions
                
            }

            #print(payload)

            response = requests.post(self.url, json=payload)
            response.raise_for_status()

            answers = response.json()['answers']

            #Calculate gm mean score
            product = 1
            
            for key in answers.keys():
                if key == 'unexpected' or key == 'useful':
                    product = product * answers[key].get("noul", 0)
            G = math.sqrt(product)
            R = answers["revision"].get("noul", 0)

            G_scores.append(G)
            R_scores.append(R)

        #Flag obs with highest score
        obs_G_id, obs_G_score = self.get_highest_G(G_scores)
        obs_R_id, obs_R_score = self.get_highest_R(R_scores)

        print(f"G: Name={observations_list[obs_G_id]}, Score={obs_G_score}")
        print(f"R: Name={observations_list[obs_R_id]}, Score={obs_R_score}")


        if obs_G_score >= self.G_threshold and obs_R_score < self.R_threshold:

            return f"Ignore your current plan. Use the following option in your next plan from the environment output: {observations_list[obs_G_id]}"

        elif obs_R_score > self.R_threshold:

            return f"Ignore your current plan. Check if the following option introduces a task revision from the environment output: {observations_list[obs_R_id]}"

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
