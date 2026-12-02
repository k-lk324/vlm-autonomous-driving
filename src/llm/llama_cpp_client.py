from typing import List
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Qwen35ChatHandler
import cv2
import base64
import numpy as np

from .base_llm import BaseLLMClient

class LlamaCppClient(BaseLLMClient):
    def __init__(self, config):
        self.model_path = config['model_path']
        self.mmproj_path = config.get('mmproj_path') 
        self.max_tokens = config.get('max_tokens', 150)
        self.temperature = config.get('temperature', 0.1)
        
        # Fetch the thinking parameter from config (defaults to False)
        self.thinking_enabled = config.get('thinking_enabled', False)

        print("[INFO] Loading Vision Handler...")
        # if self.mmproj_path:
        #     chat_handler = Qwen35ChatHandler(
        #         mmproj_path=self.mmproj_path,
        #         enable_thinking=self.thinking_enabled,
        #         preserve_thinking=False,
        #         image_max_tokens=256
        #         )
        # else:
        #     chat_handler = None
        chat_handler = None

        print("[INFO] Loading Llama.cpp Model into memory...")
        self.llm = Llama(
            model_path=self.model_path,
            chat_handler=chat_handler,
            n_ctx=2048,           # Strictly limit context to protect VRAM
            n_gpu_layers=-1,
            logits_all=False,
            verbose=True,

        )

    def generate(self, prompt: str, images: List[np.ndarray]) -> str:

        content = [{"type": "text", "text": prompt}]
        
        for img in images:
            # Convert image to base64 (assuming it's a numpy array)
            _, buffer = cv2.imencode('.jpg', img)
            b64 = base64.b64encode(buffer).decode('utf-8')
            data_uri = f"data:image/jpeg;base64,{b64}"
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
            

        # Conditionally modify system prompt to suppress thinking if disabled
        sys_prompt = "You are an ADAS driving assistant. Output only raw JSON."
        if not self.thinking_enabled:
            sys_prompt += " Do not output any thinking or reasoning steps. Output ONLY valid JSON."

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content}
        ]

        try:
            # We build kwargs to conditionally apply response_format
            kwargs = {
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            }

            # self.llm.reset()
            response = self.llm.create_chat_completion(**kwargs)

            # llama_cpp returns a Python dict natively, so we map data directly
            message = response["choices"][0]["message"]
            raw_content = message.get("content", "")
            
            # Replicate your fallback parsing logic for thinking models
            if self.thinking_enabled:
                # llama-cpp models output thinking in 'reasoning_content' or wrapped in <think> tags
                thinking = message.get("reasoning_content", "")
                res = raw_content.strip()
                
                # Manual parsing if the model injects <think> tags into standard content
                if not thinking and "<think>" in res:
                    parts = res.split("</think>")
                    if len(parts) > 1:
                        thinking = parts[0].replace("<think>", "").strip()
                        res = parts[1].strip()

                # Your requested logic: if res is empty but thinking exists, return thinking
                if not res and thinking:
                    res = thinking.strip()
                    
                return res

            else:
                # If thinking is off, strip any rogue <think> tags that bypassed the system prompt
                if "<think>" in raw_content:
                    raw_content = raw_content.split("</think>")[-1]
                return raw_content.strip()
            
        except Exception as e:
            print(f"[ERROR] llama.cpp generation failed: {e}")
            return "ERROR"