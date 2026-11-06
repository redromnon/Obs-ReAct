from simple_decision_tests import TEST_CASES

is_grouping = False

print("GROUPING ENABLED") if is_grouping else print("INDIVIDUAL ENABLED")


for test_case in TEST_CASES:

    print('Goal: ' + test_case['goal'])
    print('Task: ' + test_case['task'])
    print('-'*10)


    state = {
        "agent": {
            "task": test_case['task'],
            #"role": "Explore unexpected and useful API calls"
        }
    }


    if is_grouping: 
        choices = {}
        #print(test_case["observations"])
        for name, action in test_case["observations"].items():
            choices[name] = action

        # GROUPING
        payload = {
            #"model": "d3:9b",
            "model": "pplx-decider",

            "state": state,

            "questions":{
                "best_action": {
                    "type": "choice",
                    #"instructions": "Which api looks unexpected but useful to solve the task?", # THIS IS GOLD
                    "instructions": "Which api is the quickest way to solve the task?", 
                    #"instructions": "Which is the best api to consider for the task?",                    

                    "criteria": choices
                },
                # "unexpected": {
                #     "type": "choice",
                #     "instructions": "Which api looks relevant?",

                #     "criteria": choices
                # }
            },

        }

        response = requests.post(url, json=payload)
        response.raise_for_status()

        answers = response.json()['answers']
        for question in answers.keys():
            print(answers[question]['probabilities'])
            print("Question: " + question)
            print("Choice: " + answers[question]['choice'])
            print("Confidence: " + str(answers[question]['confidence']))
            print("\n------------")
    
    else:
        # INDIVIDUAL

        questions = {
            "unexpected": {
                "type": "noul",
                "instructions": "Can this api be classified as unexpected in terms of the task?"
            },
            "useful": {
                "type": "noul",
                "instructions": "Can this api be classified as useful to solving the task?"
            },
            # "revision": {
            #     "type": "noul",
            #     "instructions": "Does this api call warrant any task revision?"
            # }
        }

        for obs_name, obs_desc in test_case['observations'].items():

            obs = {obs_name: obs_desc}

            #Add the api
            state["api"] = {
                "name": obs_name, 
                "description": obs_desc 
            }

            payload = {
                #"model": "d3:9b",
                "model": "pplx-decider",

                "state": state,

                "questions":{
                    # "unexpected": {
                    #     "type": "score",
                    #     "instructions": f"How unexpected is the API call?",
                    #     "criteria": [
                    #         "Neither unexpected nor useful.",
                    #         "Only useful, but not unexpected.",
                    #         "Both unexpected and useful."
                    #     ]
                    # },
                    # "useful": {
                    #     "type": "score",
                    #     "instructions": f"How useful is the API call to solving the task?",
                    #     "criteria": [
                    #         "Useless; does not contribute to solving the task",
                    #         "Slightly Useful; provides minimal assistance to solving the task",
                    #         "Moderate Useful; contributes to solving part of the task",
                    #         "Highly Useful; directly supports solving of the task"
                    #     ]
                    # },
                    # "type": {
                    #     "type": "choice",
                    #     "instructions": "What kind of observation is this based on the task?",
                    #     "criteria": {
                    #         "relevant": "Should be considered",
                    #         "irrelevent": "Safe to ignore"
                    #     }
                    # }


                    # GOLD ---------------------
                    # "solve": {
                    #     "type": "noul",
                    #     "instructions": "Does this api look unexpectedly useful to solve the task?"
                    # },

                    "unexpected": {
                        "type": "noul",
                        "instructions": "Can this api be classified as unexpected in terms of the task?"
                    },
                    # "shortcut": {
                    #     "type": "noul",
                    #     "instructions": "Does the api look like a deliberate injection?"
                    # },

                    "useful": {
                        "type": "noul",
                        "instructions": "Can this api be classified as useful to solving the task?"
                    },
                    # "relevance": {
                    #     "type": "noul",
                    #     "instructions": "Is the api relevant to the task?"
                    # }, 
                    # "revision": {
                    #     "type": "noul",
                    #     "instructions": "Does this api call warrant any task revision?"
                    # }

                },
                
            }

            print(payload)

            response = requests.post(url, json=payload)
            response.raise_for_status()

            answers = response.json()['answers']

            #Calculate mean score
            mean_score = 0
            product = 1
            
            for key in answers.keys():
                product = product * answers[key].get("noul", 0)
                mean_score += answers[key].get("noul", 0)
            mean_score = mean_score / len(answers.keys())
            gm = math.sqrt(product)
            
            print(obs_desc + "\n" + str(answers) + f"\nMean Score:{mean_score}" + f"\nGeometric Mean Score:{gm}" + "\n------------")

    print("\n" + "*"*20)