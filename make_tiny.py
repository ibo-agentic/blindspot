# Build a tiny offline Qwen2-architecture model + tokenizer with a Qwen-like chat template.
import json, os
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
import sys; sys.path.insert(0, ".")
from exp1 import build_steps
corpus = [s["system"] + s["user"] for t in ("hanoi", "mult", "code") for s in build_steps(t, 50, 0)]
corpus += ["ANSWER: 123", "move = [1, 0, 1]", "next_state = [[2], [1], []]"] * 20
tk = Tokenizer(models.BPE(unk_token=None))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                     "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
os.makedirs("tiny", exist_ok=True); tok.save_pretrained("tiny")
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
Qwen2ForCausalLM(cfg).save_pretrained("tiny")
print("tiny model ready, vocab", len(tok))
