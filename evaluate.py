import de_react, baseline_react, baseline_reflact
import time

tasks = [
    #Old ones
    '23cf851_1', 
    'e7a10f8_3', 
    '0d8a4ee_2', 
    '530b157_3',

    # '530b157_2',
    # '530b157_1'
]

for task in tasks:

    for i in range(0,10):

        de_react.run(task, i)
        #baseline_react.run(task, i)
        #baseline_reflact.run(task, i)

        time.sleep(1)