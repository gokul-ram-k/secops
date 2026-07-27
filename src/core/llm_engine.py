import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from src.core.logger import logger


class LocalLLMEngine:
    def __init__(self):
        self.model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        self.pipe = None
        self._initialize_pipeline()

    def _initialize_pipeline(self):
        try:
            logger.info(f"Initializing Local LLM: {self.model_id}")
            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype="auto", device_map="cpu"
            )

            self.pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
            logger.info("Local LLM Engine ready.")
        except Exception as e:
            logger.error(f"Failed to initialize Transformers engine: {str(e)}")
            raise

    def generate(self, context: str, query: str) -> str:
        """Generates a clean answer based on RAG context."""
        if not self.pipe:
            return "LLM Engine not available."

        # 1. Define the conversation
        messages = [
            {
                "role": "system",
                "content": "You are a professional Security Operations assistant. Answer the question clearly based on the context.",
            },
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"},
        ]

        # 2. Apply chat template
        prompt = self.pipe.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 3. Generate ONLY the new tokens
        outputs = self.pipe(
            prompt,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.3,  # Lower temperature for more focused, professional answers
            top_p=0.9,
            return_full_text=False,  # THIS IS THE KEY FIX
            pad_token_id=self.pipe.tokenizer.eos_token_id,
        )

        # 4. Clean up any remaining special tokens
        raw_answer = outputs[0]["generated_text"].strip()

        # Sanity check cleanup for Qwen's specific ChatML tags
        clean_answer = (
            raw_answer.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
        )

        return clean_answer

    def verify_claim(self, context: str, claim: str) -> bool:
        """Checks if a specific claim is logically supported by the context."""
        prompt = (
            f"Context: {context}\n\n"
            f"Claim: {claim}\n\n"
            "Is the claim supported by the context? Answer only 'YES' or 'NO'."
        )

        # We use a very low temperature for strict logical checks
        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = self.pipe.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        output = self.pipe(
            formatted_prompt, max_new_tokens=5, temperature=0.1, return_full_text=False
        )
        decision = output[0]["generated_text"].strip().upper()

        return "YES" in decision


# Initialize engine
llm_engine = LocalLLMEngine()
