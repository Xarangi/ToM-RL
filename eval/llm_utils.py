import os
import openai
from openai import OpenAI, AzureOpenAI
import time
from typing import *
# from google import genai
# from google.genai.types import HarmCategory, HarmBlockThreshold


class LanguageModel:
    def __init__(self, model_name, api_key=None, temperature=0.6, model_type="openai", timeout: float = 300.0):
        self.model_name = model_name
        self.model_type = model_type
        if self.model_type not in ["openai", "gemini", "local", "azure"]:
            print("Error: Model type can only be openai, gemini, local, or azure. Using openai.")
            self.model_type = "openai"
        self.temperature = temperature
        self.timeout = timeout
        self.model = None

        if api_key is None:
            if self.model_type in ["openai", "azure"]:
                api_key = os.getenv("OPENAI_API_KEY")
            elif self.model_type == "gemini":
                api_key = os.getenv("GEMINI_API_KEY")
            else: # local
                api_key = "not-needed"

        if self.model_type == "openai":
            self.model = OpenAI(api_key=api_key, timeout=self.timeout)
        # elif self.model_type == "gemini":
        #     genai.configure(api_key=api_key)
        #     generation_config = genai.GenerationConfig(temperature=0)
        #     self.model = genai.GenerativeModel(model_name=self.model_name, generation_config=generation_config)
        elif self.model_type == "azure":
            api_version = "2025-01-01-preview"
            endpoint = "https://testingforagent.openai.azure.com/" # This is a placeholder
            self.model = AzureOpenAI(
                api_version=api_version,
                azure_endpoint=endpoint,
                api_key=api_key,
                timeout=self.timeout,
            )
        else: # local
            self.model = OpenAI(
                base_url="http://localhost:8000/v1",
                api_key=api_key,
                timeout=self.timeout,
            )

    def get_output(self, prompt: str | None = None, messages: list[dict[str, str]] | None = None, retry_count: int = 10, get_funcs: bool = False, temperature=0, tools=None, timeout: float | None = None) -> str | None:
        if self.model_type in ["openai", "local", "azure"]:
            request_timeout = timeout if timeout is not None else self.timeout

            if temperature:
                self.temperature = temperature
            
            if prompt:
                messages = [{"role": "system", "content": f"{prompt}"}]
            elif not messages:
                print("Provide either messages or a prompt")
                return ""

            while retry_count > 0:
                try:
                    if not get_funcs:
                        res = self.model.chat.completions.create(
                            model=self.model_name,
                            messages=messages,
                            temperature=self.temperature,
                            seed=0,
                            timeout=request_timeout,
                            max_completion_tokens=9000,
                        )
                        output = res.choices[0].message.content
                    else:
                        res = self.model.chat.completions.create(
                            model=self.model_name,
                            messages=messages,
                            tools=tools,
                            tool_choice="auto",
                            temperature=self.temperature,
                            seed=0,
                            timeout=request_timeout,
                        )
                        output = res.choices[0].message
                    
                    return output
                
                except openai.APITimeoutError as e:
                    print(f"Request timed out after {request_timeout} seconds. No more retries.")
                    return None # Fail and return None on timeout

                except ValueError as e:
                    print(f"Attempt failed with error: {e}")
                    retry_count -= 1
                    if retry_count > 0:
                        print("Retrying...")
                        time.sleep(10)
                    else:
                        print("All attempts failed.")
                        return None

        # if self.model_type == "gemini":
        #     if not prompt:
        #         print("Please provide a prompt.")
        #         return ""
        #     while retry_count > 0:
        #         try:
        #             ans = model.generate_content(prompt, safety_settings={
        #                 HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
        #                 HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        #                 HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
        #                 HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        #             })
        #             return ans.text.strip().strip(".")
        #         except Exception as e:
        #             print(f"Attempt failed with error: {e}")
        #             retry_count -= 1
        #             if retry_count > 0:
        #                 print("Retrying...")
        #                 time.sleep(10)
        #             else:
        #                 print("All attempts failed.")

