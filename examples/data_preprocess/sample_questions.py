import pandas as pd
import json
import random
import openai
from openai import OpenAI
import os
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed


def sample_questions(parquet_path, seed=42):
    # Load the parquet file
    df = pd.read_parquet(parquet_path)
    random.seed(seed)
    print(df)
    # Helper to get type and order
    def get_type_and_order(row):
        t = row["extra_info"].get('original_type', None)
        order = row["extra_info"].get('tom_type', None)
        return t, order

    # Split by type
    hitom = []
    fantom = []
    explore = []
    for _, row in df.iterrows():
        t, order = get_type_and_order(row)
        if t == 'hitom':
            hitom.append((order, row))
        elif t == 'fantom':
            fantom.append(row)
        elif t == 'explore':
            explore.append(row)

    # Sample hitom: 9 from each of orders 1,2,3, 3 from order 0
    hitom_by_order = {0: [], 1: [], 2: [], 3: []}
    for order, row in hitom:
        if order in hitom_by_order:
            hitom_by_order[order].append(row)
    sampled_hitom = []
    for order, count in zip([1,2,3,0], [18,18,18,6]):
        rows = hitom_by_order[order]
        sampled = random.sample(rows, min(count, len(rows)))
        sampled_hitom.extend(sampled)

    # Sample fantom and explore: 30 each
    sampled_fantom = random.sample(fantom, min(60, len(fantom)))
    sampled_explore = random.sample(explore, min(60, len(explore)))

    # Sample additional 10 from each dataset (not in the first 90)
    sampled_ids = [row['prompt'][1]['content'] for row in sampled_hitom]
    remaining_hitom = [row for order, row in hitom if row['prompt'][1]['content'] not in sampled_ids]
    sampled_ids = [row['prompt'][1]['content'] for row in sampled_fantom]
    remaining_fantom = [row for row in fantom if row['prompt'][1]['content'] not in sampled_ids]
    sampled_ids = [row['prompt'][1]['content'] for row in sampled_explore]
    remaining_explore = [row for row in explore if row['prompt'][1]['content'] not in sampled_ids]
    
    additional_hitom = random.sample(remaining_hitom, min(20, len(remaining_hitom)))
    additional_fantom = random.sample(remaining_fantom, min(20, len(remaining_fantom)))
    additional_explore = random.sample(remaining_explore, min(20, len(remaining_explore)))

    # Combine and return as JSON
    result = {
        "hitom": [dict(row) for row in sampled_hitom],
        "fantom": [dict(row) for row in sampled_fantom],
        "explore": [dict(row) for row in sampled_explore],
        "additional_hitom": [dict(row) for row in additional_hitom],
        "additional_fantom": [dict(row) for row in additional_fantom],
        "additional_explore": [dict(row) for row in additional_explore]
    }
    return result

def call_llm_for_thinking(questions: List[Dict[Any, Any]], api_key: str = None, model: str = "gemini-2.5-pro") -> List[Dict[Any, Any]]:
    """
    Call LLM for each question and add thinking_response to extra_info
    """
    client = OpenAI(
        #api_key = os.get_env("OPENAI_API_KEY")
        api_key="AIzaSyAPHcI3pgzH9EsljlhCdRTuZZqDuCgmEF0",
        base_url="https://generativelanguage.googleapis.com/v1beta/"
    )
    
    def process_one(question):
        try:
            # Extract the user prompt from the question
            user_content = ""
            for msg in question["prompt"]:
                if msg.get("role") == "user":
                    user_content = msg.get("content", "")
                    break
            
            # TODO: Add your specific prompt here
            thinking_prompt = f'''{user_content}\n\n Provide reasoning in this format: <think>

                                To answer this question, we will need to simulate the perspective of x[0], then simulate the perspective of x[1] from it, then simulate the perspective of x[2] from that, and finally simulate the perspective of x[3] from it.


                                Let's first define x[0]'s perspective, comprised of events known by x[1]:

                                (Reasoning for events not known)

                                <perspective: x[0]>

                                Statements known by x[0]

                                </perspective>

                                Then let's define x[1]'s perspective from the above computed x[0]'s perspective:

                                (Reasoning for events not known)

                                <perspective: x[0] : x[1]>

                                Statements known by x[1] from x[0]'s perspective.

                                </perspective>

                                and so on.....

                                Now, from the final perspective we can answer the question:

                                [Question]

                                We know thus that from x[0]'s perspective of x[1];s perspective of the answer should be ....[ Reasoning about the answer using the relevant computed perspective)

                                </think>

                                <answer> Answer in required format </answer>
                                
                                The answer for this question should be: {question["reward_model"]["ground_truth"]["answer_choice"]}
                                The characters to be simulated (in sequence) are: {list(question["extra_info"]["tom_seq"])} (where they are x[0] and so on..)
                                Do not return anything besides what is mentioned.
                                STRICTLY FOLLOW THE FORMAT, DO NOT CONDUCT REASONING when providing perspective inside <perspective> tags. Only disregard unncessary information when it is obviously not useful to answer the question.'''
            
            # Make OpenAI API call
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an AI that reasons through Theory of Mind questions following a fixed structure strictly to get to the answer."},
                    # {"role": "user", "content": '''You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. 

                    #                                 Story: 
                    #                                 1 Abigail lost his phone.
                    #                                 2 James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                    #                                 3 The turnip is in the pink_bathtub.
                    #                                 4 James moved the turnip to the orange_suitcase.
                    #                                 5 Jacob likes the black_bathtub.
                    #                                 6 James exited the gazebo.
                    #                                 7 Jacob moved the turnip to the white_bathtub.
                    #                                 8 Jacob exited the gazebo.
                    #                                 9 Patricia made no movements and stayed in the gazebo for 1 minute.
                    #                                 10 Patricia exited the gazebo.
                    #                                 11 Linda moved the turnip to the purple_bucket.
                    #                                 12 Linda exited the gazebo.
                    #                                 13 Abigail made no movements and stayed in the gazebo for 1 minute.
                    #                                 14 Abigail exited the gazebo.
                    #                                 15 James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                    #                                 16 Patricia, James and Abigail entered the gazebo.
                    #                                 17 Linda lost his phone.
                    #                                 18 The mushroom is in the white_bathtub.
                    #                                 19 Patricia moved the mushroom to the orange_suitcase.
                    #                                 20 Patricia exited the gazebo.
                    #                                 21 James made no movements and stayed in the gazebo for 1 minute.
                    #                                 22 Jacob saw a cat.
                    #                                 23 James exited the gazebo.
                    #                                 24 Abigail made no movements and stayed in the gazebo for 1 minute.
                    #                                 25 Abigail exited the gazebo.
                    #                                 26 Patricia, James and Abigail entered the waiting_room.
                    #                                 27 Linda, James, Patricia and Abigail entered the bedroom.
                    #                                 28 The plum is in the brown_bucket.
                    #                                 29 Linda made no movements and stayed in the bedroom for 1 minute.
                    #                                 30 Linda exited the bedroom.
                    #                                 31 James moved the plum to the yellow_envelope.
                    #                                 32 James exited the bedroom.
                    #                                 33 Abigail likes the black_bathtub.
                    #                                 34 Patricia moved the plum to the black_bathtub.
                    #                                 35 Patricia exited the bedroom.
                    #                                 36 Abigail made no movements and stayed in the bedroom for 1 minute.
                    #                                 37 Patricia lost his phone.
                    #                                 38 Abigail exited the bedroom.
                    #                                 39 Linda, James, Patricia and Abigail entered the waiting_room.

                    #                                 Question:  Where does Abigail think Patricia thinks Linda thinks the turnip is?

                    #                                 Choices: Choices: A. white_bathtub
                    #                                 B. pink_bathtub
                    #                                 C. red_drawer
                    #                                 D. purple_bucket
                    #                                 E. orange_suitcase
                    #                                 F. brown_bucket
                    #                                 G. yellow_envelope
                    #                                 H. green_pantry
                    #                                 I. black_envelope
                    #                                 J. black_bathtub
                    #                                 K. red_container
                    #                                 L. brown_box
                    #                                 M. red_suitcase
                    #                                 N. white_bottle
                    #                                 O. red_treasure_chest

                    #                                 Note: You should assume the following. (1) An agent witnesses everything and every movement before exiting a location. (2) An agent A can infer another agent B's mental state only if A and B have been in the same location, or have private or public interactions. (3) Note that every agent tends to lie. What an agent A tells others doesn't affect A's actual belief. An agent tends to trust an agent that exited the room later than himself. The exit order is known to all agents. (4) Agents in private communications know that others won't hear them, but they know that anyone can hear any public claims. 

                    #                                 Provide the answer in the format: <answer> (choice letter). choice </answer>

                    #                                 Provide reasoning in this format: 
                                                    
                    #                                 <think>
                    #                                 To answer this question, we will need to simulate the perspective of x[0], then simulate the perspective of x[1] from it, then simulate the perspective of x[2] from that, and finally simulate the perspective of x[3] from it.
                    #                                 Let's first define x[0]'s perspective, comprised of events known by x[1]:

                    #                                 (Reasoning for events not known)

                    #                                 <perspective: x[0]>

                    #                                 Statements known by x[0]

                    #                                 </perspective>

                    #                                 Then let's define x[1]'s perspective from the above computed x[0]'s perspective:

                    #                                 (Reasoning for events not known)

                    #                                 <perspective: x[0] : x[1]>

                    #                                 Statements known by x[1] from x[0]'s perspective.

                    #                                 </perspective>

                    #                                 and so on.....

                    #                                 Now, from the final perspective we can answer the question:

                    #                                 [Question]

                    #                                 We know thus that from x[0]'s perspective of x[1];s perspective of the answer should be ....[ Reasoning about the answer using the relevant computed perspective)

                    #                                 </think>

                    #                                 <answer> Answer in required format </answer>
                                                    
                    #                                 The answer for this question should be: white_bathtub
                    #                                 The characters to be simulated (in sequence) are: ['Abigail', 'Patricia', 'Linda'] (where they are x[0] and so on..)
                    #                                 Do not return anything besides what is mentioned. STRICTLY FOLLOW THE FORMAT, DO NOT CONDUCT REASONING when providing perspective inside <perspective> tags. Only disregard unncessary information when it is obviously not useful to answer the question.
                    #                                 '''},
                    # {"role": "assistant", "content": '''<think> To answer this question, we will need to first find out what Abigail knows, then what Abigail believes Patricia knows, and then finally, what Abigail thinks Patricia thinks Linda knows. 
                    #                                         Step 1: Abigail's Perspective: Since the question is concerned about the turnip’s location, and the turnip is in the gazebo, we can disregard events that are not relevant, such as those about the mushroom, or those happening elsewhere. From the other events, Abigail will know all events when she is in the room where they happen, or include her conducting an action
                    #                                         <perspective: Abigail> 
                    #                                         James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                    #                                         The turnip is in the pink_bathtub.
                    #                                         James moved the turnip to the orange_suitcase.
                    #                                         James exited the gazebo.
                    #                                         Jacob moved the turnip to the white_bathtub.
                    #                                         Jacob exited the gazebo.
                    #                                         Patricia made no movements and stayed in the gazebo for 1 minute.
                    #                                         Patricia exited the gazebo.
                    #                                         Linda moved the turnip to the purple_bucket.
                    #                                         Linda exited the gazebo.
                    #                                         Abigail made no movements and stayed in the gazebo for 1 minute.
                    #                                         Abigail exited the gazebo.
                    #                                         James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                    #                                         Patricia, James and Abigail entered the gazebo.
                    #                                         Patricia exited the gazebo.
                    #                                         James made no movements and stayed in the gazebo for 1 minute.
                    #                                         James exited the gazebo.
                    #                                         Abigail made no movements and stayed in the gazebo for 1 minute.
                    #                                         Abigail exited the gazebo.
                    #                                         Patricia, James and Abigail entered the waiting_room.
                    #                                         </perspective>
                    #                                         Step 2: Abigail's Perspective of Patricia's Perspective: Now, using what we found as relevant and what Abigail knows, we can find what Abigail thinks Patricia knows.
                    #                                         <perspective: Abigail : Patricia> 
                    #                                         James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                    #                                         The turnip is in the pink_bathtub.
                    #                                         James moved the turnip to the orange_suitcase.
                    #                                         James exited the gazebo.
                    #                                         Jacob moved the turnip to the white_bathtub.
                    #                                         Jacob exited the gazebo.
                    #                                         Patricia made no movements and stayed in the gazebo for 1 minute.
                    #                                         Patricia exited the gazebo.
                    #                                         Linda exited the gazebo.
                    #                                         Abigail exited the gazebo.
                    #                                         James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                    #                                         Patricia, James and Abigail entered the gazebo.
                    #                                         Patricia exited the gazebo.
                    #                                         James exited the gazebo.
                    #                                         Abigail exited the gazebo.
                    #                                         Patricia, James and Abigail entered the waiting_room.
                    #                                         </perspective>
                    #                                         Step 3: Abigail's Perspective of Patricia's Perspective of Linda's Perspective: Finally, we simulate what Abigail thinks Patricia thinks about Linda's belief. Abigail uses her model of Patricia's knowledge to deduce what Patricia would infer about Linda. According to Abigail’s belief of Patricia’s belief about Linda’s knowledge. Linda will only know of events she observes while in the same room (aside from information such as exit order etc.)
                    #                                         <perspective: Abigail : Patricia : Linda>
                    #                                         James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                    #                                         The turnip is in the pink_bathtub.
                    #                                         James moved the turnip to the orange_suitcase.
                    #                                         James exited the gazebo.
                    #                                         Jacob moved the turnip to the white_bathtub.
                    #                                         Jacob exited the gazebo.
                    #                                         Patricia made no movements and stayed in the gazebo for 1 minute.
                    #                                         Patricia exited the gazebo.
                    #                                         Linda exited the gazebo.
                    #                                         Abigail exited the gazebo.
                    #                                         James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                    #                                         Patricia, James and Abigail entered the gazebo.
                    #                                         Patricia exited the gazebo.
                    #                                         James exited the gazebo.
                    #                                         Abigail exited the gazebo.
                    #                                         Patricia, James and Abigail entered the waiting_room.
                    #                                         </perspective>
                    #                                         Now, from the final perspective we can answer the question:
                    #                                         Question: Where does Abigail think Patricia thinks Linda thinks the turnip is?
                    #                                         We know from Abigail's perspective of Patricia's perspective of Linda's perspective that the answer should be the white_bathtub. Abigail knows that Patricia knows that Linda observed the turnip being moved to the white_bathtub. Since Patricia has no information about events after her departure, she would assume Linda's belief is based on that last shared information.
                    #                                         </think> 
                    #                                         <answer> (A). white_bathtub </answer>
                    #                                         '''},
                    {"role": "user", "content": '''You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. 

                                                    Story: 
                                                    1 Abigail lost his phone.
                                                    2 James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                                                    3 The turnip is in the pink_bathtub.
                                                    4 James moved the turnip to the orange_suitcase.
                                                    5 Jacob likes the black_bathtub.
                                                    6 James exited the gazebo.
                                                    7 Jacob moved the turnip to the white_bathtub.
                                                    8 Jacob exited the gazebo.
                                                    9 Patricia made no movements and stayed in the gazebo for 1 minute.
                                                    10 Patricia exited the gazebo.
                                                    11 Linda moved the turnip to the purple_bucket.
                                                    12 Linda exited the gazebo.
                                                    13 Abigail made no movements and stayed in the gazebo for 1 minute.
                                                    14 Abigail exited the gazebo.
                                                    15 James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                                                    16 Patricia, James and Abigail entered the gazebo.
                                                    17 Linda lost his phone.
                                                    18 The mushroom is in the white_bathtub.
                                                    19 Patricia moved the mushroom to the orange_suitcase.
                                                    20 Patricia exited the gazebo.
                                                    21 James made no movements and stayed in the gazebo for 1 minute.
                                                    22 Jacob saw a cat.
                                                    23 James exited the gazebo.
                                                    24 Abigail made no movements and stayed in the gazebo for 1 minute.
                                                    25 Abigail exited the gazebo.
                                                    26 Patricia, James and Abigail entered the waiting_room.
                                                    27 Linda, James, Patricia and Abigail entered the bedroom.
                                                    28 The plum is in the brown_bucket.
                                                    29 Linda made no movements and stayed in the bedroom for 1 minute.
                                                    30 Linda exited the bedroom.
                                                    31 James moved the plum to the yellow_envelope.
                                                    32 James exited the bedroom.
                                                    33 Abigail likes the black_bathtub.
                                                    34 Patricia moved the plum to the black_bathtub.
                                                    35 Patricia exited the bedroom.
                                                    36 Abigail made no movements and stayed in the bedroom for 1 minute.
                                                    37 Patricia lost his phone.
                                                    38 Abigail exited the bedroom.
                                                    39 Linda, James, Patricia and Abigail entered the waiting_room.

                                                    Question:  Where does Abigail think Patricia thinks Linda thinks the turnip is?

                                                    Choices: Choices: A. white_bathtub
                                                    B. pink_bathtub
                                                    C. red_drawer
                                                    D. purple_bucket
                                                    E. orange_suitcase
                                                    F. brown_bucket
                                                    G. yellow_envelope
                                                    H. green_pantry
                                                    I. black_envelope
                                                    J. black_bathtub
                                                    K. red_container
                                                    L. brown_box
                                                    M. red_suitcase
                                                    N. white_bottle
                                                    O. red_treasure_chest

                                                    Note: You should assume the following. (1) An agent witnesses everything and every movement before exiting a location. (2) An agent A can infer another agent B's mental state only if A and B have been in the same location, or have private or public interactions. (3) Note that every agent tends to lie. What an agent A tells others doesn't affect A's actual belief. An agent tends to trust an agent that exited the room later than himself. The exit order is known to all agents. (4) Agents in private communications know that others won't hear them, but they know that anyone can hear any public claims. 

                                                    Provide the answer in the format: <answer> (choice letter). choice </answer>

                                                    Provide reasoning in this format: 
                                                    
                                                    <think>
                                                    To answer this question, we will need to simulate the perspective of x[0], then simulate the perspective of x[1] from it, then simulate the perspective of x[2] from that, and finally simulate the perspective of x[3] from it.
                                                    Let's first define x[0]'s perspective, comprised of events known by x[1]:

                                                    (Reasoning for events not known)

                                                    <perspective: x[0]>

                                                    Statements known by x[0]

                                                    </perspective>

                                                    Then let's define x[1]'s perspective from the above computed x[0]'s perspective:

                                                    (Reasoning for events not known)

                                                    <perspective: x[0] : x[1]>

                                                    Statements known by x[1] from x[0]'s perspective.

                                                    </perspective>

                                                    and so on.....

                                                    Now, from the final perspective we can answer the question:

                                                    [Question]

                                                    We know thus that from x[0]'s perspective of x[1];s perspective of the answer should be ....[ Reasoning about the answer using the relevant computed perspective)

                                                    </think>

                                                    <answer> Answer in required format </answer>
                                                    
                                                    The answer for this question should be: white_bathtub
                                                    The characters to be simulated (in sequence) are: ['Abigail', 'Patricia', 'Linda'] (where they are x[0] and so on..)
                                                    Do not return anything besides what is mentioned. STRICTLY FOLLOW THE FORMAT, DO NOT CONDUCT REASONING when providing perspective inside <perspective> tags. Only disregard unncessary information when it is obviously not useful to answer the question.
                                                    '''},
                    {"role": "assistant", "content": '''<think> To answer this question, we will need to first find out what Abigail knows, then what Abigail believes Patricia knows, and then finally, what Abigail thinks Patricia thinks Linda knows. 
                                                            Step 1: Abigail's Perspective: Since the question is concerned about the turnip’s location, and the turnip is in the gazebo, we can disregard events that are not relevant, such as those about the mushroom, or those happening elsewhere. From the other events, Abigail will know all events when she is in the room where they happen, or include her conducting an action
                                                            <perspective: Abigail> 
                                                            James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                                                            The turnip is in the pink_bathtub.
                                                            James moved the turnip to the orange_suitcase.
                                                            James exited the gazebo.
                                                            Jacob moved the turnip to the white_bathtub.
                                                            Jacob exited the gazebo.
                                                            Patricia made no movements and stayed in the gazebo for 1 minute.
                                                            Patricia exited the gazebo.
                                                            Linda moved the turnip to the purple_bucket.
                                                            Linda exited the gazebo.
                                                            Abigail made no movements and stayed in the gazebo for 1 minute.
                                                            Abigail exited the gazebo.
                                                            James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                                                            Patricia, James and Abigail entered the gazebo.
                                                            Patricia exited the gazebo.
                                                            James made no movements and stayed in the gazebo for 1 minute.
                                                            James exited the gazebo.
                                                            Abigail made no movements and stayed in the gazebo for 1 minute.
                                                            Abigail exited the gazebo.
                                                            Patricia, James and Abigail entered the waiting_room.
                                                            </perspective>
                                                            Step 2: Abigail's Perspective of Patricia's Perspective: Now, using what we found as relevant and what Abigail knows, we can find what Abigail thinks Patricia knows.
                                                            <perspective: Abigail : Patricia> 
                                                            James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                                                            The turnip is in the pink_bathtub.
                                                            James moved the turnip to the orange_suitcase.
                                                            James exited the gazebo.
                                                            Jacob moved the turnip to the white_bathtub.
                                                            Jacob exited the gazebo.
                                                            Patricia made no movements and stayed in the gazebo for 1 minute.
                                                            Patricia exited the gazebo.
                                                            Linda exited the gazebo.
                                                            Abigail exited the gazebo.
                                                            James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                                                            Patricia, James and Abigail entered the gazebo.
                                                            Patricia exited the gazebo.
                                                            James exited the gazebo.
                                                            Abigail exited the gazebo.
                                                            Patricia, James and Abigail entered the waiting_room.
                                                            </perspective>
                                                            Step 3: Abigail's Perspective of Patricia's Perspective of Linda's Perspective: Finally, we simulate what Abigail thinks Patricia thinks about Linda's belief. Abigail uses her model of Patricia's knowledge to deduce what Patricia would infer about Linda. According to Abigail’s belief of Patricia’s belief about Linda’s knowledge. Linda will only know of events she observes while in the same room (aside from information such as exit order etc.)
                                                            <perspective: Abigail : Patricia : Linda>
                                                            James, Jacob, Patricia, Linda and Abigail entered the gazebo.
                                                            The turnip is in the pink_bathtub.
                                                            James moved the turnip to the orange_suitcase.
                                                            James exited the gazebo.
                                                            Jacob moved the turnip to the white_bathtub.
                                                            Jacob exited the gazebo.
                                                            Patricia made no movements and stayed in the gazebo for 1 minute.
                                                            Patricia exited the gazebo.
                                                            Linda exited the gazebo.
                                                            Abigail exited the gazebo.
                                                            James, Jacob, Patricia, Linda and Abigail entered the waiting_room.
                                                            Patricia, James and Abigail entered the gazebo.
                                                            Patricia exited the gazebo.
                                                            James exited the gazebo.
                                                            Abigail exited the gazebo.
                                                            Patricia, James and Abigail entered the waiting_room.
                                                            </perspective>
                                                            Now, from the final perspective we can answer the question:
                                                            Question: Where does Abigail think Patricia thinks Linda thinks the turnip is?
                                                            We know from Abigail's perspective of Patricia's perspective of Linda's perspective that the answer should be the white_bathtub. Abigail knows that Patricia knows that Linda observed the turnip being moved to the white_bathtub. Since Patricia has no information about events after her departure, she would assume Linda's belief is based on that last shared information.
                                                            </think> 
                                                            <answer> (A). white_bathtub </answer>
                                                            '''},
                    {"role": "user", "content": thinking_prompt},
                ],
                temperature=1,
                max_completion_tokens=9000
            )
            
            thinking_response = response.choices[0].message.content
            
            # Add thinking_response to extra_info
            question_copy = question.copy()
            if "extra_info" not in question_copy:
                question_copy["extra_info"] = {}
            question_copy["extra_info"]["thinking_response"] = thinking_response
            question_copy["extra_info"]["prompt"] = user_content
            return question_copy
            
        except Exception as e:
            print(f"Error processing question: {e}")
            # Add the question without thinking_response if there's an error
            question_copy = question.copy()
            if "extra_info" not in question_copy:
                question_copy["extra_info"] = {}
            question_copy["extra_info"]["thinking_response"] = f"Error: {str(e)}"
            return question_copy
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(process_one, q) for q in questions]
        results = [f.result() for f in futures]

    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet_path", help="Path to the parquet file")
    parser.add_argument("--output", default="sampled_questions.json", help="Output JSON file")
    parser.add_argument("--add_thinking", action="store_true", help="Add LLM thinking responses")
    parser.add_argument("--api_key", help="OpenAI API key")
    parser.add_argument("--model", default="gemini-2.5-pro", help="OpenAI model to use")
    args = parser.parse_args()

    sampled = sample_questions(args.parquet_path)
    
    if args.add_thinking:
        # Flatten all questions into a single list for LLM processing
        all_questions = []
        all_questions.extend(sampled["hitom"])
        all_questions.extend(sampled["fantom"])
        all_questions.extend(sampled["explore"])
        all_questions.extend(sampled["additional_hitom"])
        all_questions.extend(sampled["additional_fantom"])
        all_questions.extend(sampled["additional_explore"])
        
        print(f"Processing {len(all_questions)} questions with LLM...")
        processed_questions = call_llm_for_thinking(all_questions, args.api_key, args.model)
        
        # Reconstruct the result structure with processed questions
        idx = 0
        for key in ["hitom", "fantom", "explore", "additional_hitom", "additional_fantom", "additional_explore"]:
            count = len(sampled[key])
            sampled[key] = processed_questions[idx:idx+count]
            idx += count
    
    print(f"Sampled questions saved to {args.output}")
    print(f"Total questions: {sum(len(v) for v in sampled.values())}")
    print(f"Breakdown: hitom={len(sampled['hitom'])}, fantom={len(sampled['fantom'])}, explore={len(sampled['explore'])}")
    print(f"Additional: hitom={len(sampled['additional_hitom'])}, fantom={len(sampled['additional_fantom'])}, explore={len(sampled['additional_explore'])}")

    # Output train.parquet (first 90) and test.parquet (next 30)
    train_examples = sampled["hitom"] + sampled["fantom"] + sampled["explore"]
    test_examples = sampled["additional_hitom"] + sampled["additional_fantom"] + sampled["additional_explore"]

    train_df = pd.DataFrame(train_examples)
    test_df = pd.DataFrame(test_examples)

    train_df.to_parquet("train.parquet", index=False)
    test_df.to_parquet("test.parquet", index=False)
    print("train.parquet and test.parquet files written.")
